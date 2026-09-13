"""Q3 盲评（重写）: 训练集 68 个已测基因留出 34 个，库只用其余 34 个。
问: 邻居与目标基因 GO 显著相关时，预测是否更准？"""
import sys, os, gzip, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import hypergeom, pearsonr, mannwhitneyu
from prime.data.dataset import PertDataset
from experiments.pruned_model import PrunedRetrievalModel
from prime.config import GO_GAF

sym2terms = {}
with gzip.open(GO_GAF, 'rt') as f:
    for line in f:
        if line.startswith('!'): continue
        p = line.split('\t')
        if len(p) >= 5 and p[4].startswith('GO:'): sym2terms.setdefault(p[2], set()).add(p[4])

ds = PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
m = PrunedRetrievalModel(ds, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5', k=15, calib=False)
genes = list(ds.ext_gene_names); ctrl = m.ctrl; pert = m.pert
allm = np.array(m.meas)
meas_terms = {genes[i]: sym2terms[genes[i]] for i in m.meas if genes[i] in sym2terms}
pool = sorted(meas_terms); Np = len(pool)
term2pool = {}
for g in pool:
    for t in meas_terms[g]: term2pool.setdefault(t, set()).add(g)
# 训练集每个已测基因的真实单基因 Δ
truth = {}
mm = ds.split_mask('train') & (~ds.control)
for g in allm:
    for cond in np.unique(ds.conditions[mm]):
        gs = [x for x in cond.split('+') if x != 'ctrl']
        if len(gs) == 1 and ds.gene2idx[gs[0]] == g:
            cm = mm & (ds.conditions == cond)
            if cm.sum() >= 5: truth[g] = ds.adata.X[cm].mean(0) - ctrl
            break
recs = []
for rep in range(4):
    rng = np.random.RandomState(100 + rep)
    perm = rng.permutation(len(allm)); held, keep = allm[perm[:34]], allm[perm[34:]]
    ms = set(keep.tolist()); keep_sorted = np.array(sorted(ms))
    bank2 = m.bank[keep_sorted]
    gmean = bank2.mean(0)
    for g in held:
        gi = int(g)
        if np.linalg.norm(m.Xn[gi]) < 1e-9: continue
        sim = m.Xn[keep_sorted] @ m.Xn[gi]
        idx = np.argsort(-sim)[:15]; w = np.clip(sim[idx], 0, None) ** 3
        pred = ((bank2[idx] * w[:, None]).sum(0) / w.sum()) if w.sum() > 1e-9 else gmean
        t = truth.get(g)
        if t is None: continue
        # ★ 关键: Δ 空间被一个"共同响应"方向主导（任意两条单基因 Δ 相关 ~0.99），
        #    直接算 Pearson 会饱和。故先扣掉"库内平均 Δ"这一共同分量，再算残差相关。
        pred_r, t_r = pred - gmean, t - gmean
        rho = pearsonr(pred_r, t_r)[0] if (np.std(pred_r) > 1e-9 and np.std(t_r) > 1e-9) else np.nan
        # 邻居 GO 显著性
        nbrs = [genes[keep_sorted[i]] for i in idx]
        nbrs_ann = [x for x in nbrs if x in meas_terms]
        own = sym2terms.get(genes[gi], set()); best = 1.0
        for tt in own:
            Kt = len(term2pool.get(tt, ()))
            if Kt < 2: continue
            h = sum(1 for x in nbrs_ann if tt in meas_terms[x])
            if h: best = min(best, hypergeom.sf(h - 1, Np, Kt, len(nbrs_ann)))
        recs.append(dict(rep=rep, gene=genes[gi], rho=rho, p=best,
                         top1=nbrs[0], cos=float(sim[idx[0]])))
d = pd.DataFrame(recs).dropna()
d['grp'] = np.where(d.p < 0.05, 'A 邻居 GO 显著', 'B 邻居不显著')
print(f'留出基因盲评: {len(d)} 条（4 次随机留出 × 34 基因中有单基因真值的）')
print(d.groupby('grp').rho.agg(['count', 'mean', 'median']).round(4).to_string())
a = d[d.grp.str.startswith('A')].rho; b = d[d.grp.str.startswith('B')].rho
if len(a) > 2 and len(b) > 2:
    print(f'\nMann-Whitney U: p = {mannwhitneyu(a, b).pvalue:.4f}   (Δmean = {a.mean()-b.mean():+.4f})')
print(f'\n整体（不分组）: mean rho = {d.rho.mean():.4f}   median = {d.rho.median():.4f}')
print('注: rho 已在"去共同响应分量"后计算（残差相关），否则会饱和到 0.99')
print(f'结论: {"邻居 GO 显著 → 预测更准" if a.mean()>b.mean() else "邻居 GO 显著并未带来更准的预测（见上）"}')
d.to_csv('results/interpretability_blind_eval.csv', index=False)

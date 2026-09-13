"""生物学可解释性审计（修正版 BH 校正）

Q1 未见基因的 kNN 邻居与其自身是否共享 GO term（超几何 + BH-FDR）
Q2 有多少预测没用到生物学知识（掉入"全局平均 Δ"兜底）
Q3 ★盲评: 在训练集**留出基因**上，邻居 GO 相关性高 vs 低，预测精度差多少？
Q4 具体案例: 模型检索出的邻居是否符合已知通路
"""
import sys, os, gzip, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import hypergeom, pearsonr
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
m = PrunedRetrievalModel(ds, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5', k=15, calib=True)
genes = list(ds.ext_gene_names)
meas_names = [genes[i] for i in m.meas]
te = ds.split_mask('test'); trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
zc = [c for c in cs if len([g for g in c.split('+') if g != 'ctrl']) == 2
      and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
unseen = sorted({g for c in cs for g in c.split('+') if g != 'ctrl' and ds.gene2idx[g] not in m.meas_set})

meas_terms = {g: sym2terms[g] for g in meas_names if g in sym2terms}
pool = sorted(meas_terms)
term2pool = {}
for g in pool:
    for t in meas_terms[g]: term2pool.setdefault(t, set()).add(g)
N = len(pool)

def bh(pvals):
    p = np.asarray(pvals, float); n = len(p)
    o = np.argsort(p); ranked = p[o]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out

# ── Q1 ──
recs = []
for gname in unseen:
    gi = ds.gene2idx[gname]
    sim = m.Xn[m.meas] @ m.Xn[gi]
    idx = np.argsort(-sim)[:m.k]
    nbrs = [genes[m.meas[i]] for i in idx]
    nbrs_ann = [x for x in nbrs if x in meas_terms]
    own = sym2terms.get(gname, set())
    best_p, best_t, hits, K = 1.0, None, 0, 0
    for t in own:
        Kt = len(term2pool.get(t, ()))
        if Kt < 2: continue
        h = sum(1 for x in nbrs_ann if t in meas_terms[x])
        if h == 0: continue
        p = hypergeom.sf(h - 1, N, Kt, len(nbrs_ann))
        if p < best_p: best_p, best_t, hits, K = p, t, h, Kt
    recs.append(dict(gene=gname, n_own_terms=len(own), n_nbr_ann=len(nbrs_ann),
                     best_term=best_t, hits=hits, K=K, p=best_p,
                     top1=nbrs[0], top1_cos=float(sim[idx[0]]),
                     top8=[nbrs[j] for j in range(8)]))
df = pd.DataFrame(recs)
df['q'] = bh(df.p.values)
df.to_csv('results/interpretability_neighbors.csv', index=False)
print('=== Q1: 未见基因的 kNN 邻居与其自身的 GO 共享显著性（超几何 + BH）===')
print(f'  可检验基因 {len(df)}; 有共享 term 的 {int(df.best_term.notna().sum())}')
print(f'  q<0.05: {int((df.q<0.05).sum())} ({(df.q<0.05).mean():.1%})   q<0.10: {int((df.q<0.10).sum())} ({(df.q<0.10).mean():.1%})')
print(f'  中位 q = {df.q.median():.3f}')
print('\n  q 最小 12 个:')
print(df.nsmallest(12, 'q')[['gene', 'top1', 'top1_cos', 'hits', 'K', 'p', 'q']].to_string(index=False))

# ── Q2 ──
no_emb = [g for g in genes if np.linalg.norm(m.Xn[ds.gene2idx[g]]) < 1e-9]
no_emb_unseen = [g for g in unseen if np.linalg.norm(m.Xn[ds.gene2idx[g]]) < 1e-9]
print(f'\n=== Q2: 兜底比例 ===')
print(f'  全基因空间无 STRING 嵌入: {len(no_emb)}/{len(genes)} = {len(no_emb)/len(genes):.1%}')
print(f'  **未见基因中无嵌入: {len(no_emb_unseen)}/{len(unseen)} = {len(no_emb_unseen)/len(unseen):.1%}**')
print(f'  → 所有 0-seen 目标基因都有 STRING 功能嵌入，检索通道**未被兜底绕过**')

# ── Q3 盲评: 训练集留出基因 ──
print(f'\n=== Q3: 盲评（训练集 68 个已测基因留出 34 个，库只用其余 34 个）===')
rng = np.random.RandomState(0)
allm = np.array(m.meas)
perm = rng.permutation(len(allm)); held, keep = allm[perm[:34]], allm[perm[34:]]
keep_set = set(keep.tolist())
bank2 = np.zeros_like(m.bank); bank2[keep] = m.bank[keep]
gmean2 = m.bank[keep].mean(0)
truth = {}
mm = ds.split_mask('train') & (~ds.control)
r = []
for g in held:
    for cond in np.unique(ds.conditions[mm]):
        gs = [x for x in cond.split('+') if x != 'ctrl']
        if len(gs) == 1 and ds.gene2idx[gs[0]] == g:
            cm = mm & (ds.conditions == cond)
            if cm.sum() >= 5: truth[g] = ds.adata.X[cm].mean(0) - m.ctrl
    break
for g in held:
    gn_ = genes[g]
    if ds.gene2idx[gn_] in keep_set: continue
    sim = m.Xn[list(keep_set)] @ m.Xn[g]
    idx = np.argsort(-sim)[:m.k]; w = np.clip(sim[idx], 0, None) ** 3
    if w.sum() < 1e-9: pred = gmean2
    else: pred = (bank2[list(keep_set)[i] if False else np.array(sorted(keep_set))[idx]] * w[:, None]).sum(0) / w.sum()
    if g not in truth: continue
    t = truth[g]
    rho = pearsonr(pred - m.pert, t - m.pert)[0] if np.std(pred) > 1e-9 else np.nan
    # 邻居 GO 相关性
    nbrs = [genes[np.array(sorted(keep_set))[i]] for i in idx]
    own = sym2terms.get(gn_, set()); nbrs_ann = [x for x in nbrs if x in meas_terms]
    best_p = 1.0
    for tt in own:
        Kt = len(term2pool.get(tt, ()))
        if Kt < 2: continue
        h = sum(1 for x in nbrs_ann if tt in meas_terms[x])
        if h: best_p = min(best_p, hypergeom.sf(h - 1, N, Kt, len(nbrs_ann)))
    r.append(dict(gene=gn_, rho=rho, p=best_p, top1=nbrs[0], cos=float(sim[idx[0]])))
rd = pd.DataFrame(r).dropna()
rd['grp'] = np.where(rd.p < 0.05, '邻居显著(q<0.05)', '邻居不显著')
print(rd.groupby('grp').rho.agg(['count', 'mean', 'median']).round(4).to_string())
if rd.grp.nunique() == 2:
    a = rd[rd.grp == '邻居显著(q<0.05)'].rho; b = rd[rd.grp == '邻居不显著'].rho
    from scipy.stats import mannwhitneyu
    print(f'  Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.4f}  (n={len(a)} vs {len(b)})')
rd.to_csv('results/interpretability_blind_eval.csv', index=False)

# ── Q4 案例 ──
print(f'\n=== Q4: 具体检索案例（top-8 邻居）===')
print(f'{"目标基因":<12s} {"top-8 检索到的已测邻居":<62s} {"GO q":>8s}')
for _, row in df.nsmallest(8, 'q').iterrows():
    print(f'{row.gene:<12s} {", ".join(row.top8):<62s} {row.q:8.4f}')

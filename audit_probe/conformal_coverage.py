"""检索库覆盖度作为 OOD 信号 + 组合 shift 下的共形校准（文献空白 #3/#4）

问题: 检索式模型能否给出**有覆盖率保证**的不确定度？在**零-未见组合**条件下
      （交换性 exchangeability 被明确破坏）覆盖是否失效？

设计:
  1. 覆盖度特征 c(pair): 两个基因各自的已测近邻质量（top-1 余弦、正邻居数、到最近已测基因的距离）
  2. 校准集: 训练集内可分解双基因对（用加性预测 + 检索预测）
  3. 检验 1 — 覆盖度是否预测误差？(c 与 |误差| 的 Spearman)
  4. 检验 2 — split-conformal: 在校准集上取非一致性分数的 (1-α) 分位数，
     度量到测试集上，**实际覆盖率 vs 名义覆盖率**
  5. 检验 3 — 分层覆盖: 按覆盖度分箱后覆盖率是否一致
"""
import sys, os, glob, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import spearmanr, pearsonr
from prime.data.dataset import PertDataset
from experiments.pruned_model import PrunedRetrievalModel

EMB = 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5'
ALPHA = 0.10
rows_cal, rows_test = [], []
for S in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
    m = PrunedRetrievalModel(ds, EMB, k=15, calib=True)
    X = np.asarray(ds.adata.X, np.float32)
    cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train'); te = ds.split_mask('test')
    genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
    ctrl, pert = m.ctrl, m.pert
    trc = set(np.unique(cond[tr]).tolist())

    def coverage_feats(g1, g2):
        """覆盖度：未见基因在检索库中的邻域质量"""
        out = []
        for g in (g1, g2):
            i = gi[g]
            if i in m.meas_set:
                out += [1.0, float(len(m.meas)), 0.0]           # 已测基因 = 完美覆盖
            else:
                sim = m.Xn[m.meas] @ m.Xn[i]
                if np.linalg.norm(m.Xn[i]) < 1e-9:
                    out += [0.0, 0.0, 1e3]
                else:
                    out += [float(sim.max()), float((sim > 0.3).sum()),
                            float(np.linalg.norm(m.Xn[i] - m.Xn[m.meas[sim.argmax()]]))]
        return out

    def evaluate(c, msk, split_name, store):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2: return
        gidx = [gi[g] for g in gs]
        p = m.predict_condition(gidx)
        gt = X[msk & (cond == c)].mean(0)
        dt, dp = gt - pert, p - pert
        if np.std(dt) < 1e-9 or np.std(dp) < 1e-9: return
        r = pearsonr(dp, dt)[0]
        # 非一致性分数 = |corr_all_allpert - 1|（越差越大）
        ntr = sum(1 for g in gs if f'{g}+ctrl' in trc or f'ctrl+{g}' in trc)
        store.append(dict(seed=S, cond=c, score=1.0 - r, corr=r, n_train=ntr,
                          **{f'c{i}': v for i, v in enumerate(coverage_feats(*gs))}))

    for c in np.unique(cond[tr]):
        if c == 'ctrl': continue
        evaluate(c, tr, 'train', rows_cal)
    for c in np.unique(cond[te]):
        if c == 'ctrl': continue
        evaluate(c, te, 'test', rows_test)

CAL = pd.DataFrame(rows_cal); TEST = pd.DataFrame(rows_test)
CAL.to_csv('results/conformal_cal.csv', index=False); TEST.to_csv('results/conformal_test.csv', index=False)
CF = [c for c in CAL.columns if c.startswith('c')]
print(f'校准集 {len(CAL)} 条（训练集内双基因条件）; 测试集 {len(TEST)} 条')
print(f'  测试集 n_train 分布: {TEST.n_train.value_counts().to_dict()}')
print(f'  ★ 校准集里"含未见基因"的条件数: {int((CAL[["c0","c3"]].min(axis=1) < 1.0).sum())}/{len(CAL)}')
print(f'  ★ 测试集里"含未见基因"的条件数: {int((TEST[["c0","c3"]].min(axis=1) < 1.0).sum())}/{len(TEST)}')
print(f'    → 若校准集为 0，则校准与测试的覆盖度分布**完全不重叠**（正是 shift 的本质）')

# 合成覆盖度分数（越大 = 覆盖越好）
for D in (CAL, TEST):
    # 注意: 不能叫 'cov' —— 会与 pandas 的 DataFrame.cov() 方法冲突，属性访问会拿到方法
    cos_min = D[['c0', 'c3']].min(axis=1)          # 两基因各自 top-1 余弦的最小值（未见基因取 1.0）
    nbr_min = D[['c1', 'c4']].min(axis=1).clip(0, 10) / 10
    dist_max = D[['c2', 'c5']].max(axis=1).clip(0, 1)
    D['cov_score'] = (cos_min + nbr_min + (1 - dist_max)) / 3
    # 只保留"真正未见"基因的覆盖度（已测基因的覆盖度是平凡的 1.0，会把信号稀释）
    unseen_flag = D[['c0', 'c3']].min(axis=1) < 1.0
    D['has_unseen'] = unseen_flag
    D['cov_unseen'] = np.where(unseen_flag, D['cov_score'], np.nan)

print(f'\n=== 检验 1: 覆盖度是否预测误差？===')
for tag, D in [('校准集(训练对)', CAL), ('测试集(全部)', TEST),
               ('测试集 0-seen', TEST[TEST.n_train == 0]), ('测试集 2-seen', TEST[TEST.n_train == 2])]:
    if len(D) < 8: continue
    rho = spearmanr(D['cov_score'], D['score']).statistic
    print(f'  {tag:16s} n={len(D):3d}  Spearman(cov, |error|) = {rho:+.3f}  '
          f'平均误差 {D.score.mean():.3f}')

print(f'\n=== 检验 2: split-conformal 覆盖率（名义 {1-ALPHA:.0%}）===')
q = np.quantile(CAL.score.values, 1 - ALPHA)
print(f'  校准集 {1-ALPHA:.0%} 分位的非一致性分数 q = {q:.4f}')
for tag, D in [('同分布(测试集全部)', TEST), ('0-seen 子集', TEST[TEST.n_train == 0]),
               ('1-seen 子集', TEST[TEST.n_train == 1]), ('2-seen 子集', TEST[TEST.n_train == 2])]:
    if len(D) == 0: continue
    cov = float((D['score'] <= q).mean())
    print(f'  {tag:20s} n={len(D):3d}  实际覆盖 {cov:.1%}  '
          f'({"✅ 达标" if abs(cov-(1-ALPHA))<0.10 else "❌ 偏离"})')

print(f'\n=== 检验 3: 分层覆盖（按覆盖度分箱）===')
if len(TEST) >= 20:
    T2 = TEST.dropna(subset=['cov_unseen']).copy()
    if len(T2) >= 20:
        T2['bin'] = pd.qcut(T2['cov_unseen'], 4, labels=['Q1低覆盖', 'Q2', 'Q3', 'Q4高覆盖'], duplicates='drop')
        g = T2.groupby('bin', observed=True).agg(n=('score', 'size'),
                                                 覆盖_率=('score', lambda s: float((s <= q).mean())),
                                                 平均误差=('score', 'mean'),
                                                 平均覆盖度=('cov_unseen', 'mean'))
        print(g.round(3).to_string())
    else:
        print(f'  可分层样本不足（含未见基因的测试条件 {len(T2)} 条）')

"""交互项的量化（文献空白 #4）:
 (a) ‖I(A,B)‖ / ‖Δ_A + Δ_B‖  逐条件 —— 无人报告过这个比值
 (b) 加性 vs 交互 的方差份额
 (c) 交互项能否从网络特征预测: 分别测 sign / rank / magnitude
 (d) 三个部分各能解释真值 Δ_{A+B} 多少（方差分解）
"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, spearmanr, hypergeom
from prime.data.dataset import PertDataset
from prime.config import PPI_LINKS, PPI_ALIASES

# ── STRING 网络（外部先验，用于特征）──
import torch
from prime.graph.build import build_ppi_graph

rows = []
for s in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{s}.h5ad', seed=s, device='cpu')
    X = np.asarray(ds.adata.X, np.float32)
    cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train')
    ctrl = X[tr & ctrl_m].mean(0)
    genes = list(ds.ext_gene_names)
    # 单基因库（训练集）
    single = {}
    m = tr & (~ctrl_m)
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 1:
            cm = m & (cond == c)
            if cm.sum() >= 5: single[gs[0]] = X[cm].mean(0) - ctrl
    # 全部双基因条件（数据集内，用其自身细胞）
    pairs = []
    for c in np.unique(cond[~ctrl_m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 2:
            cm = (~ctrl_m) & (cond == c)
            if cm.sum() >= 5 and all(g in single for g in gs):
                pairs.append((c, gs, X[cm].mean(0) - ctrl))
    print(f'seed{s}: 单基因 {len(single)}, 可分解双基因条件 {len(pairs)}', flush=True)
    for c, gs, d_ab in pairs:
        add = single[gs[0]] + single[gs[1]]
        I = d_ab - add
        rows.append(dict(seed=s, cond=c, g1=gs[0], g2=gs[1],
                         n_add=np.linalg.norm(add), n_I=np.linalg.norm(I), n_true=np.linalg.norm(d_ab),
                         ratio=np.linalg.norm(I) / max(np.linalg.norm(add), 1e-12),
                         cos_I_add=float(I @ add / (np.linalg.norm(I)*np.linalg.norm(add) + 1e-12)),
                         cos_true_add=float(d_ab @ add / (np.linalg.norm(d_ab)*np.linalg.norm(add) + 1e-12))))
df = pd.DataFrame(rows)
df.to_csv('results/interaction_quant.csv', index=False)
print(f'\n===== (a) 交互项 / 加性项 幅度比（{len(df)} 条双基因条件，含训练+测试）=====')
print(df.ratio.describe(percentiles=[.1,.25,.5,.75,.9]).round(4).to_string())
print(f'\n  cos(I, additive) 均值 = {df.cos_I_add.mean():+.4f}  (≈0 表示交互与加性正交)')
print(f'  cos(Δ_true, additive) 均值 = {df.cos_true_add.mean():+.4f}')
# (b) 方差份额 (逐条件)
share = (df.n_add**2) / (df.n_add**2 + df.n_I**2)
print(f'\n===== (b) 加性项占 (‖add‖²+‖I‖²) 的份额 =====')
print(f'  均值 {share.mean():.4f}  中位 {share.median():.4f}  → 交互项份额 {1-share.mean():.4f}')
print(f'  注: Norman2019 原文报 additive 线性模型 R²=0.71；本项目该口径给出加性份额 {share.mean():.3f}')

# ── (c) 网络特征能否预测交互 ──
ds = PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
same = sorted(set(df.g1) | set(df.g2))
ei, ew, adj, nlink = build_ppi_graph(genes, PPI_LINKS, PPI_ALIASES, cutoff=400)
gi = {g: i for i, g in enumerate(genes)}
deg = np.asarray((adj > 0).sum(1)).ravel()
# 训练集已测基因集合（用于"连通到已测基因数"）
meas = sorted(single.keys())
feat = []
for _, r in df[df.seed == 0].iterrows():
    i, j = gi[r.g1], gi[r.g2]
    direct = float(adj[i, j])
    a_i = (np.asarray(adj[i]) > 0)
    a_j = (np.asarray(adj[j]) > 0)
    cn = float(np.logical_and(a_i, a_j).sum())          # distance-2 共同邻居
    d1 = float(deg[i]); d2 = float(deg[j])
    # 到已测基因的连通数
    ms = [gi[g] for g in meas if g in gi]
    c1 = float(a_i[ms].sum()); c2 = float(a_j[ms].sum())
    feat.append(dict(cond=r.cond, direct_edge=direct, common_nbr=cn,
                     deg_min=min(d1, d2), deg_max=max(d1, d2),
                     conn_meas_min=min(c1, c2), conn_meas_max=max(c1, c2),
                     n_I=r.n_I, ratio=r.ratio))
F = pd.DataFrame(feat).merge(df[df.seed == 0][['cond', 'cos_I_add', 'ratio', 'n_add']], on='cond')
# GO 相似度（用图缓存里的 membership）
import glob, torch
mem = None
for c in sorted(glob.glob('graphs/gobip_*.pt')):
    o = torch.load(c)
    if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == len(genes):
        mem = o[2].float().numpy(); break
if mem is not None:
    inter = mem @ mem.T; rs = mem.sum(1, keepdims=True); un = rs + rs.T - inter
    jac = np.where(un > 0, inter / np.clip(un, 1e-9, None), 0.0)
    F['go_jaccard'] = [float(jac[gi[a], gi[b]]) for a, b in zip(F.cond.str.split('+').str[0], F.cond.str.split('+').str[1])]
    print(f'  GO Jaccard 特征已加入')
print(f'\n===== (c) 网络特征 vs 交互项（seed0, n={len(F)}）=====')
for f in ['direct_edge', 'common_nbr', 'deg_min', 'conn_meas_min']:
    if F[f].std() < 1e-9: continue
    r1 = pearsonr(F[f], F.n_I)[0]; r2 = spearmanr(F[f], F.n_I).corr
    r3 = pearsonr(F[f], F.ratio)[0]
    print(f'  {f:15s} vs ‖I‖: pearson={r1:+.3f} spearman={r2:+.3f} | vs ratio: {r3:+.3f}')
print(f'\n  ‖I‖ 自身分布: mean={F.n_I.mean():.3f} std={F.n_I.std():.3f}  '
      f'(变异系数 {F.n_I.std()/F.n_I.mean():.3f})')
F.to_csv('results/interaction_network_features.csv', index=False)
print('\n已保存 results/interaction_quant.csv, interaction_network_features.csv')

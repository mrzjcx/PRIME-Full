"""★ 细胞状态依赖的**有功效检验**（Kang 配对设计）

数据: Kang 2018 PBMC — 同一 IFN-β 刺激 × 10 种细胞类型，每格 203–2215 细胞。
这是本项目第一次有能力可靠测量 Δ（对比 Round 2 的 RPE1: 单批次 Δ 方向不可靠）。

问三个问题:
  Q1 交互项有多大？ —— Δ(stim | 细胞类型 c) 在不同 c 之间的差异
     与"同细胞内抽样噪声"比较（Ratio>1 才说明是真状态效应）
  Q2 状态条件化能否提升泛化？ —— 留出一种细胞类型，比较
     (a) 全局平均 Δ  (b) 由**连续细胞状态坐标**预测的 Δ
  Q3 连续坐标 vs 离散细胞类型标签，哪个更好？
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

A = anndata.read_h5ad('/workspace/data/kang_normalized_hvg.h5ad')
X = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
o = A.obs
ct = np.asarray(o['seurat_annotations'].astype(str).values)
stim = np.asarray(o['stim'].astype(str).values) == 'STIM'
types = sorted(set(ct))
print(f'细胞 {X.shape[0]}, 基因 {X.shape[1]}, 细胞类型 {len(types)}')

# ── 每 (细胞类型, 刺激) 的伪 bulk ──
mu, n = {}, {}
for t in types:
    for s, lab in [(False, 'ctrl'), (True, 'stim')]:
        m = (ct == t) & (stim == s)
        n[(t, lab)] = int(m.sum())
        mu[(t, lab)] = X[m].mean(0) if m.sum() else None
D = {t: (mu[(t, 'stim')] - mu[(t, 'ctrl')]) for t in types
     if n[(t, 'stim')] >= 50 and n[(t, 'ctrl')] >= 50}
print(f'可用细胞类型（两类各≥50 细胞）: {len(D)}')
print('  ' + ' | '.join(f'{t}({n[(t,"ctrl")]}/{n[(t,"stim")]})' for t in D))

# ── Q1: Δ 的跨细胞类型一致性 + 与噪声比 ──
Dm = np.stack(list(D.values())); keys = list(D)
print(f'\n=== Q1: 状态依赖有多大？ ===')
Dn = Dm / (np.linalg.norm(Dm, axis=1, keepdims=True) + 1e-12)
S = Dn @ Dn.T; iu = np.triu_indices(len(keys), 1)
print(f'  跨细胞类型 Δ 的两两余弦: 均值 {S[iu].mean():+.3f} 中位 {np.median(S[iu]):+.3f}')
print(f'  ‖Δ‖ 均值 {np.linalg.norm(Dm,axis=1).mean():.3f}')
# 抽样噪声下界: 每格内随机对半
rng = np.random.RandomState(0); noise = []
for t in keys:
    for s in [False, True]:
        idx = np.where((ct == t) & (stim == s))[0]
        pm = rng.permutation(len(idx)); h = len(idx) // 2
        noise.append(np.linalg.norm(X[idx[pm[:h]]].mean(0) - X[idx[pm[h:]]].mean(0)) / np.sqrt(2))
noise = np.mean(noise)
print(f'  组内抽样噪声 ‖δ‖ ≈ {noise:.3f}')
print(f'  → 细胞类型间 Δ 差异的幅度: {np.mean([np.linalg.norm(Dm[i]-Dm[j]) for i in range(len(keys)) for j in range(i+1,len(keys))]):.3f}')
print(f'  → 比值(类型间差异 / 抽样噪声) ≈ '
      f'{np.mean([np.linalg.norm(Dm[i]-Dm[j]) for i in range(len(keys)) for j in range(i+1,len(keys))])/noise:.2f}')

# ── Q2: 留一细胞类型 —— 状态条件化 vs 全局平均 ──
print(f'\n=== Q2: 留一细胞类型（LOSO）泛化 ===')
ctrl_mean = {t: mu[(t, 'ctrl')] for t in keys}
# 控制态坐标: 各类型 ctrl 伪 bulk 的前 20 PC
C = np.stack([ctrl_mean[t] for t in keys])
Cs = StandardScaler().fit_transform(C)
pca = PCA(n_components=min(5, len(keys) - 1)).fit(Cs)
Z = pca.transform(Cs)
print(f'  控制态坐标 {Z.shape}（解释方差 {pca.explained_variance_ratio_.round(3)}）')
res = {'全局平均Δ': [], '状态坐标回归': [], '残差+状态坐标': []}
for i, t in enumerate(keys):
    tr = [j for j in range(len(keys)) if j != i]
    dt_true = Dm[i]
    # (a) 全局平均
    pred_a = Dm[tr].mean(0)
    # (b) 状态坐标 → Δ 的线性映射（在训练类型上拟合）
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Z[tr], Dm[tr])
    pred_b = m.predict(Z[[i]])[0]
    # (c) 残差: 先扣训练类型平均，再回归残差到状态坐标
    base = Dm[tr].mean(0)
    resid = Dm[tr] - base[None, :]
    mr = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Z[tr], resid)
    pred_c = base + mr.predict(Z[[i]])[0]
    for k, p in [('全局平均Δ', pred_a), ('状态坐标回归', pred_b), ('残差+状态坐标', pred_c)]:
        r = pearsonr(p, dt_true)[0] if np.std(p) > 1e-9 and np.std(dt_true) > 1e-9 else 0.0
        res[k].append(r)
print(f'  {"方法":<16s} {"平均 corr":>10s} {"中位":>8s}')
for k, v in res.items():
    print(f'  {k:<16s} {np.mean(v):10.4f} {np.median(v):8.4f}')
from scipy.stats import mannwhitneyu
a, b = np.array(res['全局平均Δ']), np.array(res['状态坐标回归'])
print(f'\n  状态坐标 vs 全局平均: 差值 {b.mean()-a.mean():+.4f}, Mann-Whitney p = {mannwhitneyu(a,b).pvalue:.3f}')

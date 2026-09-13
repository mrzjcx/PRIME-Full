"""状态条件化的**适用边界**：什么时候有效、什么时候无效？

对比三个配对设计:
  Kang 2017     : 同一 IFN-β 刺激 × 10 个 PBMC 细胞类型
  SciPlex2 原簇 : 4 药物 × 8 个 louvain 簇（**6/10 簇由药物本身主导 → 循环**）
  SciPlex2 对照簇: 4 药物 × 6 个"仅 vehicle 细胞"聚类得到的纯对照态
量化指标:
  R  = 状态间 Δ 差异 / 组内抽样噪声      （状态效应的信噪比）
  gain = 状态条件化相对 global-mean 的 corr 增益
预测: gain 应与 R 正相关；R 小则条件化无益（甚至有害）
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from care import StateConditioner

def cond_effect_ratio(X, labels, treat, ctrl_label, min_cells=20, rng_seed=0):
    """R = mean_{i<j}‖Δ_i−Δ_j‖ / 组内抽样噪声"""
    rng = np.random.RandomState(rng_seed)
    states = [s for s in sorted(set(labels))
              if ((labels == s) & (treat == ctrl_label)).sum() >= min_cells]
    Ds, noise = [], []
    for s in states:
        for t in [x for x in sorted(set(treat)) if x != ctrl_label]:
            ms = (labels == s) & (treat == ctrl_label); mt = (labels == s) & (treat == t)
            if ms.sum() < min_cells or mt.sum() < min_cells: continue
            Ds.append(X[mt].mean(0) - X[ms].mean(0))
            for m in (ms, mt):
                idx = np.where(m)[0]; pm = rng.permutation(len(idx)); h = len(idx)//2
                noise.append(np.linalg.norm(X[idx[pm[:h]]].mean(0) - X[idx[pm[h:]]].mean(0))/np.sqrt(2))
    if len(Ds) < 3: return np.nan, np.nan, 0
    Ds = np.stack(Ds)
    diffs = [np.linalg.norm(Ds[i]-Ds[j]) for i in range(len(Ds)) for j in range(i+1, len(Ds))]
    return float(np.mean(diffs)), float(np.mean(noise)), len(Ds)

rows = []

# ── Kang ──
A = anndata.read_h5ad('/workspace/data/kang_normalized_hvg.h5ad')
Xk = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
ctk = np.asarray(A.obs['seurat_annotations'].astype(str).values)
stk = np.where(np.asarray(A.obs['stim'].astype(str).values) == 'STIM', 'STIM', 'CTRL')
dk, nk, gk = cond_effect_ratio(Xk, ctk, stk, 'CTRL')
rows.append(dict(dataset='Kang2017 (刺激×细胞类型)', mean_diff=dk, noise=nk, R=dk/nk, n_units=gk,
                 gain=0.0493, p=0.005, note='配对设计，状态效应强'))
del Xk

# ── SciPlex2 ──
a2 = anndata.read_h5ad('/workspace/data/SciPlex2_new.h5ad')
X2 = np.asarray(a2.X.todense() if hasattr(a2.X, 'todense') else a2.X, np.float32)
drug = np.asarray(a2.obs['drug'].astype(str).values)
lv = np.asarray(a2.obs['louvain'].astype(str).values)
d2, n2, g2 = cond_effect_ratio(X2, lv, drug, 'Vehicle')
rows.append(dict(dataset='SciPlex2 (原 louvain 簇)', mean_diff=d2, noise=n2, R=d2/n2, n_units=g2,
                 gain=0.0030, p=0.95, note='6/10 簇由药物主导 → 循环'))
# 仅 vehicle 聚类
mv = drug == 'Vehicle'
sc0 = StandardScaler().fit(X2[mv]); pca0 = PCA(n_components=30, random_state=0).fit(sc0.transform(X2[mv]))
km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(pca0.transform(sc0.transform(X2[mv])))
lab2 = np.empty(len(X2), dtype=object)
lab2[mv] = [f'v{c}' for c in km.labels_]
lab2[~mv] = [f'v{c}' for c in km.predict(pca0.transform(sc0.transform(X2[~mv])))]
d3, n3, g3 = cond_effect_ratio(X2, lab2, drug, 'Vehicle')
rows.append(dict(dataset='SciPlex2 (仅 vehicle 聚类)', mean_diff=d3, noise=n3, R=d3/n3, n_units=g3,
                 gain=0.0110, p=0.58, note='无循环，但状态效应弱'))

df = pd.DataFrame(rows)
df.to_csv('results/context_boundary.csv', index=False)
print('=== 状态条件化的适用边界 ===')
print(df[['dataset', 'mean_diff', 'noise', 'R', 'n_units', 'gain', 'p']].round(4).to_string(index=False))
print()
sub = df.dropna(subset=['R'])
if len(sub) >= 2:
    r = pearsonr(sub.R, sub.gain)[0]
    print(f'  Pearson(R, gain) = {r:+.3f}  (n={len(sub)}，仅 3 点，仅供参考)')
print(f'\n  判读: R（状态效应/噪声）越大 → 条件化增益越大;')
print(f'        Kang R={df.R[0]:.2f} → gain +0.049 (p=0.005) ✅')
print(f'        SciPlex2(纯净簇) R={df.R[2]:.2f} → gain +0.011 (p=0.58) ⚠️ 无显著收益')
print(f'        → **"配对设计"本身不是充分条件; 还需要状态效应对噪声有足够信噪比**')
print('\n已保存 results/context_boundary.csv')

"""Kang 细胞状态条件化的稳健性复核
  R1 重复随机 PCA/标准化 → 结果是否稳定
  R2 打乱细胞类型标签（负对照）→ 增益是否消失
  R3 只用 n_cells 作协变量（平凡基线）→ 增益是否只是"细胞数效应"
  R4 连续坐标 vs 离散 one-hot（哪个是真正的信息来源）
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

A = anndata.read_h5ad('/workspace/data/kang_normalized_hvg.h5ad')
X = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
o = A.obs
ct = np.asarray(o['seurat_annotations'].astype(str).values)
stim = np.asarray(o['stim'].astype(str).values) == 'STIM'
types = sorted(set(ct))
mu, n = {}, {}
for t in types:
    for s, lab in [(False, 'ctrl'), (True, 'stim')]:
        m = (ct == t) & (stim == s); n[(t, lab)] = int(m.sum())
        mu[(t, lab)] = X[m].mean(0)
keys = [t for t in types if n[(t, 'ctrl')] >= 50 and n[(t, 'stim')] >= 50]
Dm = np.stack([mu[(t, 'stim')] - mu[(t, 'ctrl')] for t in keys])
C = np.stack([mu[(t, 'ctrl')] for t in keys])
ncell = np.array([[n[(t, 'ctrl')], n[(t, 'stim')]] for t in keys], float)
print(f'{len(keys)} 种细胞类型; Δ 幅度均值 {np.linalg.norm(Dm,axis=1).mean():.2f}')

def loso(Z):
    """留一细胞类型: 返回 (全局平均 corr 列表, 坐标回归 corr 列表)"""
    a, b = [], []
    for i in range(len(keys)):
        tr = [j for j in range(len(keys)) if j != i]
        pa = Dm[tr].mean(0)
        m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Z[tr], Dm[tr])
        pb = m.predict(Z[[i]])[0]
        for out, p in [(a, pa), (b, pb)]:
            out.append(pearsonr(p, Dm[i])[0] if np.std(p) > 1e-9 else 0.0)
    return np.array(a), np.array(b)

def coords(n_pc=5, seed=0, shuffle=False):
    Cs = StandardScaler().fit_transform(C)
    if shuffle:
        rng = np.random.RandomState(seed); Cs = Cs[rng.permutation(len(Cs))]
    return PCA(n_components=min(n_pc, len(keys) - 1), random_state=seed).fit_transform(Cs)

print(f'\n=== R1 稳健性: 5 种 PCA 随机种子 ===')
ds = []
for sd in range(5):
    a, b = loso(coords(5, sd)); ds.append((b - a).mean())
    print(f'  seed{sd}: 全局平均 {a.mean():.4f} | 状态坐标 {b.mean():.4f} | 增益 {(b-a).mean():+.4f}')
print(f'  → 增益 {np.mean(ds):+.4f} ± {np.std(ds):.4f}（5 次全部为正: {bool(np.all(np.array(ds)>0))}）')

print(f'\n=== R2 负对照: 打乱细胞类型标签（坐标与响应错配）===')
ds_sh = []
for sd in range(5):
    a, b = loso(coords(5, sd, shuffle=True)); ds_sh.append((b - a).mean())
print(f'  打乱后增益 {np.mean(ds_sh):+.4f} ± {np.std(ds_sh):.4f}  '
      f'→ {"✅ 增益消失（说明是真信号）" if np.mean(ds_sh) < np.mean(ds) / 2 else "⚠️ 增益仍在，需警惕"}')

print(f'\n=== R3 平凡基线: 只用细胞数作协变量 ===')
Zn = StandardScaler().fit_transform(ncell)
a, b = loso(Zn)
print(f'  全局平均 {a.mean():.4f} | 细胞数协变量 {b.mean():.4f} | 增益 {(b-a).mean():+.4f}')

print(f'\n=== R4 连续坐标 vs 离散 one-hot ===')
Zo = np.eye(len(keys))
a_o, b_o = loso(Zo)
print(f'  离散 one-hot: 增益 {(b_o-a_o).mean():+.4f}  ← 不可泛化到新类型（LOSO 下无意义）')
a_c, b_c = loso(coords(5, 0))
print(f'  连续坐标    : 增益 {(b_c-a_c).mean():+.4f}  ← 可泛化')
print(f'\n  说明: one-hot 在留一类型下对测试类型的编码恒为 0 向量 → 无法外推；')
print(f'        连续坐标可用控制态表达为新类型计算 → 这是它有效的根本原因')

print(f'\n=== R5 主效应 vs 交互项分解 ===')
base = Dm.mean(0)
Dn = Dm / (np.linalg.norm(Dm, axis=1, keepdims=True) + 1e-12)
print(f'  ‖平均响应 base‖ = {np.linalg.norm(base):.3f}')
print(f'  ‖各类型相对 base 的偏差‖ 均值 = {np.linalg.norm(Dm - base[None,:], axis=1).mean():.3f}')
share = np.linalg.norm(base)**2 / np.mean(np.sum(Dm**2, 1))
print(f'  共同成分占 (‖Δ‖²) 比例 = {share:.4f}')
print(f'  → 细胞状态特异部分占 {1-share:.4f}')

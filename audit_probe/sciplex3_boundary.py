"""SciPlex3 的 R（状态效应信噪比）—— 为边界曲线加第 4 个点

结构: 746 个 drug_dose 各出现在 **2 个 culture_plate**，每 plate 196–238 个 vehicle 细胞。
局限: 只有 2 个 plate → 无法做留一状态的条件化（训练集只剩 1 个状态），
      因此这里**只算 R**（数据本身的属性），并对比前三个数据集。
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())

a = anndata.read_h5ad('/workspace/data/SciPlex3_K562.h5ad')
o = a.obs
dd = np.asarray(o['drug_dose'].astype(str).values)
cp = np.asarray(o['culture_plate'].astype(str).values)
veh = np.asarray(o['vehicle'].astype(str).values) == 'True'
X = a.X
import scipy.sparse as sp
print(f'SciPlex3: {a.shape}; vehicle {int(veh.sum())}; drugs {len(set(dd))}')

# 为提速取高变基因子集（按方差 top 3000，在 vehicle 细胞上算）
print('  选取高变基因…', flush=True)
Xv = X[veh]
if sp.issparse(Xv): Xv = np.asarray(Xv.todense(), np.float32)
else: Xv = np.asarray(Xv, np.float32)
v = Xv.var(0); keep = np.argsort(-v)[:3000]
print(f'  保留 {len(keep)} 个基因')

def pb(mask):
    M = X[mask]
    M = np.asarray(M.todense(), np.float32) if sp.issparse(M) else np.asarray(M, np.float32)
    return M[:, keep].mean(0)

plates = sorted(set(cp))
mu_veh = {p: pb(veh & (cp == p)) for p in plates}
rng = np.random.RandomState(0)
diffs, noises = [], []
df = pd.DataFrame({'d': dd, 'p': cp, 'v': veh})
g = df[~df.v].groupby(['d', 'p']).size().reset_index(name='n')
g = g[g.n >= 20]
d2p = g.groupby('d').p.apply(list)
multi = [d for d, ps in d2p.items() if len(ps) >= 2]
print(f'  跨 ≥2 plate 且各 ≥20 细胞的 drug_dose: {len(multi)}', flush=True)
D = {}
for d in multi:
    for p in d2p[d][:2]:
        m = (dd == d) & (cp == p) & (~veh)
        D.setdefault(d, {})[p] = (pb(m), m.sum())
        idx = np.where(m)[0]; pm = rng.permutation(len(idx)); h = len(idx)//2
        noises.append(np.linalg.norm(pb(idx[pm[:h]]) - pb(idx[pm[h:]]))/np.sqrt(2))
for d, pd_ in D.items():
    ps = sorted(pd_)
    if len(ps) < 2: continue
    Dl = [pd_[p][0] - mu_veh[p] for p in ps]
    diffs.append(np.linalg.norm(Dl[0] - Dl[1]))
R3 = float(np.mean(diffs)) / float(np.mean(noises))
print(f'\n=== SciPlex3 ===')
print(f'  跨 plate 的 Δ 差异均值: {np.mean(diffs):.4f}')
print(f'  组内抽样噪声:          {np.mean(noises):.4f}')
print(f'  **R = {R3:.3f}**')
print(f'  注: 这里"状态"是 culture plate（技术重复性质），不是真正的生物学状态 →')
print(f'      R 接近 1 表示 plate 间差异与抽样噪声同量级（= 无真实状态效应）')

# 汇总: 若主脚本已生成前三行则合并，否则单独存一份（避免被覆盖后丢失）
base = pd.read_csv('results/context_boundary.csv') if os.path.exists('results/context_boundary.csv') else pd.DataFrame()
new = pd.DataFrame([dict(dataset='SciPlex3 (plate 作状态)', mean_diff=float(np.mean(diffs)),
                         noise=float(np.mean(noises)), R=R3, n_units=len(diffs),
                         gain=np.nan, p=np.nan,
                         note='仅 2 个 plate → 无法留一状态；plate 为技术性重复')])
new = new.reindex(columns=list(base.columns)) if len(base) else new
out = pd.concat([base, new], ignore_index=True).drop_duplicates('dataset', keep='last')
out.to_csv('results/context_boundary.csv', index=False)
print(f'\n=== 边界曲线（4 点）===')
print(out[['dataset', 'R', 'gain', 'p']].round(4).to_string(index=False))
sub = out.dropna(subset=['gain'])
from scipy.stats import pearsonr
print(f'\n  Pearson(R, gain) = {pearsonr(sub.R, sub.gain)[0]:+.3f}（{len(sub)} 点）')

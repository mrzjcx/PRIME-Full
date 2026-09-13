"""上下文依赖检验 v2（用无抽样的 RPE1，保留 batch×perturbation 交叉结构）

判据:
  对同一 perturbation，在多个 batch 上分别估计 Δ_b，与总体 Δ̄ 比较:
    dev_batch   = mean_b ‖Δ_b − Δ̄‖        （含上下文效应 + 抽样噪声）
    noise_within= 同 batch 内随机对半的差异  （纯抽样噪声）
  若 dev_batch ≫ noise_within → 同一扰动在不同上下文下响应确实不同
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())

A = anndata.read_h5ad('data_rpe1_nosub/replogle_rpe1/replogle_rpe1_0.h5ad')
print(f'细胞 {A.n_obs}  基因 {A.n_vars}', flush=True)
X = np.asarray(A.X, np.float32)
o = A.obs
pert = o['perturbation'].astype(str).values
batch = o['batch'].values
ctrl = o['control'].values.astype(bool)
print(f'对照 {int(ctrl.sum())} 细胞; 扰动 {len(np.unique(pert))}; batch {len(np.unique(batch))}', flush=True)
mu_all = X[ctrl].mean(0)
rng = np.random.RandomState(0)
rows = []
MIN = 10
for p in np.unique(pert):
    if p == 'non-targeting': continue
    m = pert == p
    bs = [b for b in np.unique(batch[m]) if int((m & (batch == b)).sum()) >= MIN]
    if len(bs) < 2: continue
    Ds, ns, noises = [], [], []
    for b in bs:
        idx = np.where(m & (batch == b))[0]
        cm = X[idx]
        Ds.append(cm.mean(0) - mu_all)
        ns.append(len(idx))
        pm = rng.permutation(len(idx)); h = len(idx) // 2
        noises.append(np.linalg.norm(cm[pm[:h]].mean(0) - cm[pm[h:]].mean(0)) / np.sqrt(2))
    Ds = np.stack(Ds); Dm = Ds.mean(0)
    dev = float(np.mean([np.linalg.norm(x - Dm) for x in Ds]))
    pairs = [Ds[i] @ Ds[j] / (np.linalg.norm(Ds[i]) * np.linalg.norm(Ds[j]) + 1e-12)
             for i in range(len(Ds)) for j in range(i + 1, len(Ds))]
    rows.append(dict(pert=p, n_batch=len(bs), n_cells=int(m.sum()),
                     norm_D=float(np.linalg.norm(Dm)), dev_batch=dev,
                     noise_within=float(np.mean(noises)), cos_pair=float(np.mean(pairs))))
df = pd.DataFrame(rows)
df.to_csv('results/context_batch_rpe1.csv', index=False)
print(f'\n纳入 perturbation（跨 ≥2 batch，各 ≥{MIN} 细胞）: {len(df)}', flush=True)
print(df[['n_batch', 'norm_D', 'dev_batch', 'noise_within', 'cos_pair']].describe().round(3).to_string())
r = df.dev_batch / df.noise_within
print(f'\n★ 批间偏差 / 批内噪声 = {r.mean():.3f}  (中位 {r.median():.3f}, IQR {r.quantile(.25):.2f}–{r.quantile(.75):.2f})')
print(f'    >1 的比例: {(r>1).mean():.1%}  ({int((r>1).sum())}/{len(r)})')
print(f'★ 跨 batch 的 Δ 两两余弦 = {df.cos_pair.mean():+.3f} (中位 {df.cos_pair.median():+.3f})')
from scipy.stats import wilcoxon
print(f'★ Wilcoxon(dev_batch vs noise_within): p = {wilcoxon(df.dev_batch, df.noise_within).pvalue:.3e}')
print(f'\n判读: 比值 ≫1 且余弦显著 <1 → 交互/响应方向依赖上下文 → 细胞状态条件化有价值')
print('已保存 results/context_batch_rpe1.csv')

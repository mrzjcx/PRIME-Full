"""真正的上下文依赖检验（用 batch，而非 seed）

背景: Norman 的三个 seed 文件**表达值完全相同**，只有 split 标签不同
      → 不能用 seed 当上下文。
RPE1 有 56 个 batch（且同一 perturbation 跨多个 batch）→ 可用 batch 作上下文代理。
检验: Δ_g 的"批间变异"是否超出"批内抽样噪声"？
      超出 → 同一 perturbation 在不同上下文下响应确实不同（context-dependent）
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())

A = anndata.read_h5ad('data_new/replogle_rpe1/replogle_rpe1_0.h5ad')
X = np.asarray(A.X, np.float32)
o = A.obs
pert = o['perturbation'].astype(str).values
batch = o['batch'].values
ctrl = o['control'].values.astype(bool)
print(f'细胞 {X.shape[0]}  扰动 {len(np.unique(pert))}  batch {len(np.unique(batch))}  对照 {int(ctrl.sum())}')
print(f'  (对照的 batch 数: {len(np.unique(batch[ctrl]))})')

# 对照均值（全局 + 逐 batch）
mu_all = X[ctrl].mean(0)
mu_b = {b: X[ctrl & (batch == b)].mean(0) for b in np.unique(batch[ctrl])
        if int((ctrl & (batch == b)).sum()) >= 5}
print(f'  有 ≥5 对照细胞的 batch: {len(mu_b)}')

rows = []
for p in np.unique(pert):
    if p == 'non-targeting': continue
    m = pert == p
    # 该 perturbation 出现在哪些 batch，且每个 batch ≥5 细胞
    bs = [b for b in np.unique(batch[m]) if int((m & (batch == b)).sum()) >= 5]
    if len(bs) < 2: continue
    Ds = []
    for b in bs:
        cm = m & (batch == b)
        base = mu_b.get(b, mu_all)
        Ds.append(X[cm].mean(0) - base)
    Ds = np.stack(Ds)
    Dm = Ds.mean(0)
    dev = np.mean([np.linalg.norm(x - Dm) for x in Ds])     # 批间偏差
    # 批内技术噪声: 每个 batch 内随机对半
    noise = []
    for b in bs:
        idx = np.where(m & (batch == b))[0]
        if len(idx) < 10: continue
        rng = np.random.RandomState(0); pm = rng.permutation(len(idx)); h = len(idx)//2
        noise.append(np.linalg.norm(X[idx[pm[:h]]].mean(0) - X[idx[pm[h:]]].mean(0)) / np.sqrt(2))
    noise = np.mean(noise) if noise else np.nan
    rows.append(dict(pert=p, n_batch=len(bs), norm_D=np.linalg.norm(Dm),
                     dev_batch=dev, noise_within=noise,
                     cos_pair=np.mean([Ds[i] @ Ds[j] / (np.linalg.norm(Ds[i])*np.linalg.norm(Ds[j])+1e-12)
                                       for i in range(len(Ds)) for j in range(i+1, len(Ds))])) )
df = pd.DataFrame(rows).dropna()
df.to_csv('results/context_from_batch.csv', index=False)
print(f'\n=== 纳入 perturbation: {len(df)}（跨 ≥2 batch，各 ≥5 细胞）===')
print(df[['n_batch','norm_D','dev_batch','noise_within','cos_pair']].describe().round(3).to_string())
ratio = df.dev_batch / df.noise_within
print(f'\n  ★ 批间偏差 / 批内噪声 = {ratio.mean():.3f} (中位 {ratio.median():.3f})')
print(f'     比值 >1 的 perturbation: {int((ratio>1).sum())}/{len(ratio)} = {(ratio>1).mean():.1%}')
print(f'  ★ 跨 batch 的 Δ 两两余弦 = {df.cos_pair.mean():+.3f} (中位 {df.cos_pair.median():+.3f})')
print(f'     → 若显著 <1，说明同一 perturbation 的响应在不同上下文下**确实不同**')
from scipy.stats import wilcoxon
print(f'  Wilcoxon(dev_batch vs noise_within): p = {wilcoxon(df.dev_batch, df.noise_within).pvalue:.3e}')
print('\n已保存 results/context_from_batch.csv')

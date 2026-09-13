"""交互项的方向是"基因对的属性"还是"上下文的属性"？
分解（对同时在多个 split 中出现的基因对）:
   I_seed(pair) = I_mean(pair)  +  ΔI_seed            ← 对间一致部分 + 上下文特异部分
判据: 若 ‖ΔI‖ ≳ ‖I_mean‖ → 交互方向主要是上下文依赖的 → 细胞状态条件化有价值
对照: 同一 split 内把细胞随机对半 → 技术噪声下界
"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset

D = {}
for S in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
    X = np.asarray(ds.adata.X, np.float32)
    cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train'); genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
    ctrl = X[tr & ctrl_m].mean(0)
    m = tr & (~ctrl_m)
    single = {}
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 1:
            cm = m & (cond == c)
            if cm.sum() >= 5: single[gs[0]] = X[cm].mean(0) - ctrl
    for c in np.unique(cond[~ctrl_m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2 or not all(g in single for g in gs): continue
        cm = (~ctrl_m) & (cond == c)
        if cm.sum() < 5: continue
        key = tuple(sorted(gs))
        d = X[cm].mean(0) - ctrl
        I = d - single[gs[0]] - single[gs[1]]
        D.setdefault(key, {})[S] = (I, int(cm.sum()))
print(f'数据集内出现的双基因对数: {len(D)}')
multi = {k: v for k, v in D.items() if len(v) >= 2}
print(f'至少在 2 个 split 中出现的对数: {len(multi)}')

norms_mean, norms_dev, cos_pairs, snr = [], [], [], []
for k, v in multi.items():
    Is = [v[s][0] for s in sorted(v)]
    Im = np.mean(np.stack(Is), 0)
    devs = [I - Im for I in Is]
    norms_mean.append(np.linalg.norm(Im))
    norms_dev.append(np.mean([np.linalg.norm(x) for x in devs]))
    # 两两余弦
    for a in range(len(Is)):
        for b in range(a + 1, len(Is)):
            ca = Is[a] @ Is[b] / (np.linalg.norm(Is[a]) * np.linalg.norm(Is[b]) + 1e-12)
            cos_pairs.append(ca)
print(f'\n=== 交互项的"对一致性" vs "上下文变异"（n={len(multi)} 对）===')
print(f'  ‖I_mean(pair)‖ 平均      = {np.mean(norms_mean):.4f}   (对间共同的交互成分)')
print(f'  ‖I_seed − I_mean‖ 平均   = {np.mean(norms_dev):.4f}   (上下文特异成分)')
print(f'  → 上下文成分 / 共同成分   = {np.mean(norms_dev)/np.mean(norms_mean):.3f}')
print(f'  跨 split 余弦(I_s, I_s\') 平均 = {np.mean(cos_pairs):+.4f}  (中位 {np.median(cos_pairs):+.4f})')
print(f'  → 若余弦 ≈ 0 或负，说明交互方向在不同上下文中**不一致**')

# 技术噪声下界: 同一 split 内随机对半
rng = np.random.RandomState(0); noise = []
for S in [0]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
    X = np.asarray(ds.adata.X, np.float32); cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train'); ctrl = X[tr & ctrl_m].mean(0)
    m = tr & (~ctrl_m)
    single = {}
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 1:
            cm = m & (cond == c)
            if cm.sum() >= 5: single[gs[0]] = X[cm].mean(0) - ctrl
    cnt = 0
    for c in np.unique(cond[~ctrl_m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2 or not all(g in single for g in gs): continue
        cm = (~ctrl_m) & (cond == c); idx = np.where(cm)[0]
        if len(idx) < 10: continue
        pm = rng.permutation(len(idx)); h = len(idx) // 2
        d1 = X[idx[pm[:h]]].mean(0) - ctrl; d2 = X[idx[pm[h:]]].mean(0) - ctrl
        I1 = d1 - single[gs[0]] - single[gs[1]]; I2 = d2 - single[gs[0]] - single[gs[1]]
        noise.append(np.linalg.norm(I1 - I2) / 2)
        cnt += 1
        if cnt >= 40: break
print(f'\n  技术噪声下界（同条件内随机对半，n={len(noise)}）: ‖ΔI_noise‖ ≈ {np.mean(noise):.4f}')
print(f'  → 上下文成分 / 技术噪声 = {np.mean(norms_dev)/np.mean(noise):.3f}')
print(f'     (>1 表示跨 split 的交互差异**超出**抽样噪声，是真的上下文效应)')
np.save('results/interaction_context_norms.npy', np.array([np.mean(norms_mean), np.mean(norms_dev), np.mean(noise)]))

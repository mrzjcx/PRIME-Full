"""0-seen 案例研究图: 预测 vs 真实 Δ 散点（全基因 + top-20 DE）, PRIME-F vs GEARS。

用法: python3 analysis/case_study_figures.py --seed 0 --conditions FOXF1+FOXL2 MAP2K3+MAP2K6
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--method', default='v33')
ap.add_argument('--baseline', default='gears')
ap.add_argument('--conditions', nargs='+',
                default=['FOXF1+FOXL2', 'MAP2K3+MAP2K6', 'MAP2K3+IKZF3'])
args = ap.parse_args()

ds = PertDataset('/workspace/systema/data/norman2019/norman2019_%d.h5ad' % args.seed,
                 seed=args.seed, device='cpu')
pert_mean = ds.pert_centroid('train')
ctrl_mean = ds.ctrl_mean('train')

def load(tag, cond):
    p = pd.read_csv(os.path.join(RES, f'Norman2019_{args.seed}_{tag}_post-pred.csv'), index_col=0)
    g = pd.read_csv(os.path.join(RES, f'Norman2019_{args.seed}_{tag}_post-gt.csv'), index_col=0)
    cols = [c for c in p.columns if c != 'n_train']
    return p.loc[cond, cols].values.astype(float), g.loc[cond, cols].values.astype(float)

fig, axes = plt.subplots(len(args.conditions), 3, figsize=(13, 4 * len(args.conditions)))
if len(args.conditions) == 1:
    axes = axes[None, :]
for row, cond in enumerate(args.conditions):
    gt_all = None
    for col, tag in enumerate([args.method, args.baseline]):
        try:
            pred, gt = load(tag, cond)
        except KeyError:
            print(f'{cond} 不在 {tag} 预测中, 跳过'); continue
        gt_all = gt
        a, b = pred - pert_mean, gt - pert_mean
        # top-20 DE（按 ctrl 参考的真值排序）
        de = np.argsort(np.abs(gt - ctrl_mean))[-20:]
        r_all = pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0
        r_de = pearsonr(a[de], b[de])[0] if np.std(a[de]) > 1e-9 else 0
        ax = axes[row, col]
        ax.scatter(b, a, s=3, alpha=0.25, color='steelblue', label='all genes')
        ax.scatter(b[de], a[de], s=26, color='crimson', marker='^',
                   edgecolor='k', linewidth=0.3, label='top-20 DE')
        lim = [min(b.min(), a.min()), max(b.max(), a.max())]
        ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.6)
        ax.set_title(f'{cond} — {tag}\nr_all={r_all:.3f}, r_20DE={r_de:.3f}', fontsize=10)
        ax.set_xlabel('true Δ (pert-centroid ref.)'); ax.set_ylabel('predicted Δ')
        ax.legend(fontsize=7, loc='upper left')
    # 第三列: 提升幅度条形图
    pk, _ = load(args.method, cond); pb, _ = load(args.baseline, cond)
    de = np.argsort(np.abs(gt_all - ctrl_mean))[-20:]
    ax = axes[row, 2]
    idx = np.argsort(np.abs(gt_all - ctrl_mean))[-30:][::-1]
    x = np.arange(len(idx))
    ax.bar(x - 0.2, (pb - pert_mean)[idx], 0.4, label=args.baseline, color='gray')
    ax.bar(x + 0.2, (pk - pert_mean)[idx], 0.4, label=args.method, color='crimson')
    ax.plot(x, (gt_all - pert_mean)[idx], 'k.', ms=4, label='true')
    ax.set_title(f'{cond} — per-gene comparison (top-30 DE)', fontsize=10)
    ax.set_xlabel('top-30 DE genes'); ax.set_ylabel('Δ (pert-centroid ref.)')
    ax.legend(fontsize=8)
plt.tight_layout()
out = os.path.join(FIG, f'case_study_0seen_seed{args.seed}.png')
plt.savefig(out, dpi=160, bbox_inches='tight')
print(f'保存: {out}')

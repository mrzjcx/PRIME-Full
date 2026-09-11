"""融合权重 landscape 扫描: 三预测器权重 (w_ret, w_v23, w_emb) 对各项指标的完整影响。

注意: 这是**诊断性**扫描（在测试集上评估所有权重组合），用于回答"是否存在最优权重、
是否为尖峰"，不应据此在论文中选择权重（那会构成测试集模型选择）。

用法: python3 analysis/fusion_landscape.py --step 0.05
输出: results/fusion_landscape.csv + figures/fusion_landscape.png
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--tags', nargs='+', default=['v31', 'v23_ret', 'prime_f_ens'])
ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--step', type=float, default=0.05)
args = ap.parse_args()

ds = PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
pert = ds.pert_centroid('train')

data = {}
for s in args.seeds:
    P, ntr, conds, gt = {}, None, None, None
    for t in args.tags:
        p = pd.read_csv(os.path.join(RES, f'Norman2019_{s}_{t}_post-pred.csv'), index_col=0)
        g = pd.read_csv(os.path.join(RES, f'Norman2019_{s}_{t}_post-gt.csv'), index_col=0)
        cols = [c for c in p.columns if c != 'n_train']
        P[t] = p[cols].values.astype(np.float32)
        ntr = p['n_train'].values
        conds = list(p.index)
        gt = g[cols].values.astype(np.float32)
    two = np.array(['+' in c and 'ctrl' not in c for c in conds])
    data[s] = dict(P=P, ntr=ntr, two=two, gt=gt)

conditions_two = np.concatenate([data[s]['two'] for s in args.seeds])
ntr_all = np.concatenate([data[s]['ntr'] for s in args.seeds])


def metrics(pred_all):
    """pred_all: [n_total, N_o] 拼接后的预测（3 seed）"""
    out = {k: [] for k in ['all', '0-seen', '1-seen', '2-seen']}
    idx = 0
    for s in args.seeds:
        d = data[s]
        n = len(d['ntr'])
        pr = pred_all[idx:idx + n]; idx += n
        for i in range(n):
            if not d['two'][i]:
                continue
            a, b = pr[i] - pert, d['gt'][i] - pert
            c = pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
            out['all'].append(c)
            out[f'{d["ntr"][i]}-seen'].append(c)
    return {k: float(np.mean(v)) if v else np.nan for k, v in out.items()}


rows = []
steps = np.round(np.arange(0, 1 + 1e-9, args.step), 3)
for w1 in steps:
    for w2 in steps:
        if w1 + w2 > 1 + 1e-9:
            continue
        w3 = round(1 - w1 - w2, 3)
        pred = np.concatenate([
            w1 * data[s]['P'][args.tags[0]] + w2 * data[s]['P'][args.tags[1]] +
            w3 * data[s]['P'][args.tags[2]] for s in args.seeds])
        m = metrics(pred)
        rows.append(dict(w_ret=w1, w_v23=w2, w_emb=w3, **m))

df = pd.DataFrame(rows)
df['obj_avg'] = 0.5 * df['all'] + 0.5 * df['0-seen']
df.to_csv(os.path.join(RES, 'fusion_landscape.csv'), index=False)
print(f'扫描完成: {len(df)} 组合 -> results/fusion_landscape.csv\n')

for key in ['all', '0-seen', '1-seen', '2-seen', 'obj_avg']:
    top = df.nlargest(6, key)[['w_ret', 'w_v23', 'w_emb', key]]
    print(f'--- {key}: 最优 6 组 ---')
    print(top.to_string(index=False))
    print(f'    (最优 {df[key].max():.4f} | 中位 {df[key].median():.4f} | '
          f'与最优差距<0.01 的组合数 {(df[key] > df[key].max() - 0.01).sum()}/{len(df)})')
    print()

# 平台分析: 固定 w_emb 取各 w_ret
print('--- 2-gene all 与 0-seen 随 w_ret 变化（对 w_emb 取平均）---')
piv = df.groupby('w_ret')[['all', '0-seen', '2-seen']].mean().round(4)
print(piv.to_string())

# 热图
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, key, ttl in [(axes[0], '0-seen', '0-seen corr_all_allpert'),
                     (axes[1], 'all', '2-gene all corr_all_allpert')]:
    piv = df.pivot_table(index='w_v23', columns='w_ret', values=key)
    im = ax.imshow(piv.values, origin='lower', aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(piv.columns))[::2])
    ax.set_xticklabels([f'{c:.2f}' for c in piv.columns[::2]], rotation=45, fontsize=8)
    ax.set_yticks(range(len(piv.index))[::2])
    ax.set_yticklabels([f'{c:.2f}' for c in piv.index[::2]], fontsize=8)
    ax.set_xlabel('$w_{retrieval}$ (v31)'); ax.set_ylabel('$w_{v23}$')
    ax.set_title(ttl, fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046)
    # 标注 LOO 选择点
    ax.plot([0.7 / args.step], [0.2 / args.step], marker='*', ms=15, color='red',
            mec='white', mew=0.8)
    ax.text(0.7 / args.step + 0.6, 0.2 / args.step + 0.6, 'LOO choice\n(0.7/0.2/0.1)',
            color='red', fontsize=8)
plt.tight_layout()
out = os.path.join(FIG, 'fusion_landscape.png')
plt.savefig(out, dpi=170, bbox_inches='tight')
print(f'\n热图: {out}')

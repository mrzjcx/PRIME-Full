"""把各数据集的逐条件双指标结果汇总成论文用对比表（Systema 指标 + 传统指标）。

用法:
  python3 audit_probe/summarize_dual.py --out results/DUAL_METRICS_SUMMARY.md
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

ap = argparse.ArgumentParser()
ap.add_argument('--pattern', default='dual_metrics_*.csv')
ap.add_argument('--out', default=os.path.join(RES, 'DUAL_METRICS_SUMMARY.md'))
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(RES, args.pattern)))
if not files:
    raise SystemExit('未找到 dual_metrics_*.csv')
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.drop_duplicates(['dataset', 'seed', 'condition', 'method'])

SYS_M = ['corr_all_allpert', 'corr_20de_allpert', 'mse_20de']
TRAD_M = ['corr_all', 'corr_20de', 'mse_20de_ctrl', 'corr_20de_predDE']
DISC_M = ['centroid_acc', 'centroid_acc_norm', 'centroid_rank', 'centroid_rank_norm']
ALL_M = SYS_M + TRAD_M + DISC_M

SCEN = [('2-gene all', lambda d: d.one_gene == '2-gene'),
        ('2-gene 0-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 0)),
        ('2-gene 1-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 1)),
        ('2-gene 2-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 2)),
        ('1-gene', lambda d: d.one_gene == '1-gene')]

METHOD_ORDER = ['pf_p', 'pf_p_calib', 'v31', 'v33', 'additive', 'zeroknow', 'bl',
                'gears', 'scgpt_ft', 'matching-mean', 'nonctl-mean']
METHOD_LABEL = {'pf_p': 'PRIME-F-P', 'pf_p_calib': 'PRIME-F-P(校准)', 'v31': 'v31 检索通路',
                'v33': 'v33 融合(含神经)', 'additive': '加性基线(零参数)',
                'zeroknow': '零知识(全局均值Δ)', 'bl': '非参数基线(nonctl/matching)',
                'gears': 'GEARS', 'scgpt_ft': 'scGPT(ft)',
                'matching-mean': 'matching-mean', 'nonctl-mean': 'nonctl-mean'}


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f'{v:.{nd}f}'


lines = ['# 新数据集 / 新基线 双指标对比（Systema 指标 + 传统指标）', '']
lines.append(f'> 自动生成: `audit_probe/summarize_dual.py` ｜ 数据源: '
             f'{len(files)} 个逐条件结果文件 ｜ 逐条件 {len(df)} 行')
lines.append('>')
lines.append('> **Systema 指标**（O_pert 参考，只在训练集上估计 → 零泄漏）: '
             '`corr_all_allpert` / `corr_20de_allpert` / `mse_20de`')
lines.append('> **传统指标**（ctrl 参考）: `corr_all` / `corr_20de` / `mse_20de_ctrl` / '
             '`corr_20de_predDE`（用预测自身 top-20 DE 选基因，不依赖真值，更严格）')
lines.append('> **判别性指标**: `centroid_acc`（预测是否更接近自身 GT 质心）/ '
             '`centroid_rank`（自身质心距离排名百分位，越小越好）/ '
             '`*_norm` = 幅度归一化版（剔除"预测幅度偏小"的混杂，只考察方向）')
lines.append('')

for ds in sorted(df.dataset.unique()):
    sub = df[df.dataset == ds]
    nseed = sub.seed.nunique()
    lines.append(f'## {ds}（{nseed} seed）')
    lines.append('')
    for label, fn in SCEN:
        s = sub[fn(sub)]
        if not len(s):
            continue
        methods = [m for m in METHOD_ORDER if m in set(s.method)]
        methods += [m for m in sorted(set(s.method)) if m not in methods]
        lines.append(f'### {label}（n={len(s)}）')
        lines.append('')
        lines.append('| 方法 | corr_all_allpert | corr_20de_allpert | mse_20de | '
                     'corr_all | corr_20de | mse_20de_ctrl | corr_20de_predDE | '
                     'centroid_acc | centroid_acc_norm | centroid_rank |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for m in methods:
            x = s[s.method == m]
            g = {k: x[k].mean() for k in ALL_M}
            lines.append(f'| {METHOD_LABEL.get(m, m)} | ' +
                         ' | '.join(fmt(g[k]) for k in
                                    ['corr_all_allpert', 'corr_20de_allpert', 'mse_20de',
                                     'corr_all', 'corr_20de', 'mse_20de_ctrl',
                                     'corr_20de_predDE', 'centroid_acc',
                                     'centroid_acc_norm', 'centroid_rank']) + ' |')
        lines.append('')

    # 逐 seed 稳定性（0-seen / 1-gene 场景）
    lines.append('### 逐 seed 明细（corr_all_allpert）')
    lines.append('')
    piv = sub.pivot_table(index='method', columns=['seed'],
                          values='corr_all_allpert', aggfunc='mean')
    piv['mean'] = piv.mean(1)
    piv['std'] = piv.drop(columns='mean').std(1)
    lines.append(piv.round(4).to_string())
    lines.append('')

text = '\n'.join(lines)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
open(args.out, 'w').write(text)
print(text[:3000])
print(f'\n...\n已写出: {args.out}')

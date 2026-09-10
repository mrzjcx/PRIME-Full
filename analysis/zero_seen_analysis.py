"""0-seen 逐条件分析: PRIME-F vs 基线在 0-seen 条件上的逐条对比（论文案例研究素材）。

用法: python3 analysis/zero_seen_analysis.py [--method v33] [--baseline gears]
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

ap = argparse.ArgumentParser()
ap.add_argument('--method', default='v33')
ap.add_argument('--baseline', default='gears')
ap.add_argument('--evals', nargs='+', default=['systema_eval_v33.csv',
                                               'systema_eval_v31.csv',
                                               'systema_eval_prime_f_ens.csv'])
ap.add_argument('--out', default='zero_seen_per_condition.csv')
args = ap.parse_args()

frames = [pd.read_csv(os.path.join(RES, f)) for f in args.evals
          if os.path.exists(os.path.join(RES, f))]
df = pd.concat(frames, ignore_index=True).drop_duplicates(['method', 'condition', 'seed'])
two = df[(df.one_gene == '2-gene') & (df.n_train == 0)]

a = two[two.method == args.method].sort_values(['seed', 'condition'])
b = two[two.method == args.baseline].sort_values(['seed', 'condition'])
m = a.merge(b, on=['seed', 'condition'], suffixes=('_pf', '_base'))
m['delta'] = m.corr_all_allpert_pf - m.corr_all_allpert_base

print(f'0-seen 条件 {len(m)} 条 | {args.method} 均值 {m.corr_all_allpert_pf.mean():.3f} | '
      f'{args.baseline} {m.corr_all_allpert_base.mean():.3f} | Δ={m.delta.mean():+.3f}')
print(f'{args.method} 更优: {(m.delta > 0).sum()}/{len(m)} ({(m.delta > 0).mean() * 100:.0f}%)')
try:
    _, p = wilcoxon(m.delta)
    print(f'Wilcoxon p={p:.2e}')
except Exception:
    pass
print('\n提升最大 10 条:')
print(m.nlargest(10, 'delta')[['condition', 'seed', 'corr_all_allpert_pf',
                               'corr_all_allpert_base', 'delta']].to_string(index=False))
print('\n下降最大 5 条:')
print(m.nsmallest(5, 'delta')[['condition', 'seed', 'corr_all_allpert_pf',
                               'corr_all_allpert_base', 'delta']].to_string(index=False))
by_cond = m.groupby('condition')[['corr_all_allpert_pf', 'corr_all_allpert_base', 'delta']].mean()
print('\n按条件平均（Top 8）:')
print(by_cond.sort_values('delta', ascending=False).head(8).to_string())
out = os.path.join(RES, args.out)
m.to_csv(out, index=False)
by_cond.sort_values('delta', ascending=False).to_csv(
    os.path.join(RES, args.out.replace('.csv', '_by_condition.csv')))
print(f'\n保存: {out}')

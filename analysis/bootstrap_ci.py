"""Bootstrap 95% 置信区间（按条件重采样）与配对差异检验。

用法: python3 analysis/bootstrap_ci.py --methods v33 gears --metric corr_all_allpert
"""
import argparse, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

ap = argparse.ArgumentParser()
ap.add_argument('--eval-files', nargs='+', default=['systema_eval_v33.csv',
                                                    'systema_eval_v31.csv',
                                                    'systema_eval_prime_f_ens.csv'])
ap.add_argument('--methods', nargs='+', default=['v33', 'v31', 'gears', 'prime_f_ens'])
ap.add_argument('--metric', default='corr_all_allpert')
ap.add_argument('--n-boot', type=int, default=5000)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

frames = []
for f in args.eval_files:
    p = os.path.join(RES, f)
    if os.path.exists(p):
        frames.append(pd.read_csv(p))
df = pd.concat(frames, ignore_index=True)
df = df[df.dataset == 'Norman2019'].drop_duplicates(['method', 'condition', 'seed'])
two = df[df.one_gene == '2-gene']

rng = np.random.RandomState(args.seed)
print(f'指标: {args.metric}  (bootstrap {args.n_boot} 次, 按条件重采样)\n')
print(f'{"方法":<14} {"场景":<10} {"均值":>8} {"95% CI":>18} {"n":>5}')
print('-' * 62)
for m in args.methods:
    sub = two[two.method == m]
    if len(sub) == 0:
        continue
    for scen, mask in [('all', sub.n_train >= 0), ('0-seen', sub.n_train == 0),
                       ('1-seen', sub.n_train == 1), ('2-seen', sub.n_train == 2)]:
        vals = sub[mask][args.metric].values
        if len(vals) == 0:
            continue
        boot = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(args.n_boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f'{m:<14} {scen:<10} {vals.mean():>8.4f}   [{lo:>6.4f}, {hi:>6.4f}] {len(vals):>5}')

# 配对差异 bootstrap (v33 vs 其他)
base = args.methods[0]
print(f'\n配对差异 ({base} − 对照, 同条件配对重采样):')
for other in args.methods[1:]:
    a = two[two.method == base].sort_values(['seed', 'condition'])
    b = two[two.method == other].sort_values(['seed', 'condition'])
    m = a.merge(b, on=['seed', 'condition'], suffixes=('_a', '_b'))
    for scen, mask in [('all', m.n_train_a >= 0), ('0-seen', m.n_train_a == 0)]:
        d = (m[mask][f'{args.metric}_a'] - m[mask][f'{args.metric}_b']).values
        if len(d) == 0:
            continue
        boot = [rng.choice(d, len(d), replace=True).mean() for _ in range(args.n_boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sig = 'YES' if lo > 0 else ('NO' if hi < 0 else 'no')
        print(f'  {base} vs {other:<12} [{scen:<6}] Δ={d.mean():+.4f}  '
              f'95% CI [{lo:+.4f}, {hi:+.4f}]  显著={sig}')

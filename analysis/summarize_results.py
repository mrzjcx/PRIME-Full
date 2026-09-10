"""汇总所有官方 Systema 评估结果为论文表格（markdown + CSV）。

用法: python3 analysis/summarize_results.py
"""
import os, sys, glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
pd.set_option('display.width', 250)

FILES = {
    'Norman2019': ['systema_eval_prime_f_ens.csv', 'systema_eval_v26.csv',
                   'systema_eval_fusion.csv', 'systema_eval_fusion2.csv'],
    'ReplogleK562': ['systema_eval_v26_replogle.csv', 'systema_eval_replogle_prime_f.csv'],
    'Adamson2016': ['systema_eval_v26_adamson.csv', 'systema_eval_adamson_partial.csv'],
}
SCEN = [('2-gene all', lambda d: d.one_gene == '2-gene'),
        ('0-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 0)),
        ('1-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 1)),
        ('2-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 2)),
        ('1-gene', lambda d: d.one_gene == '1-gene')]
METRICS = ['corr_all', 'corr_all_allpert', 'corr_20de_allpert', 'mse_20de', 'jaccard']


def load_all(dataset):
    frames = []
    for f in FILES.get(dataset, []):
        p = os.path.join(RES, f)
        if os.path.exists(p):
            df = pd.read_csv(p)
            df = df[df.dataset == dataset] if 'dataset' in df.columns else df
            frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=['method', 'condition', 'seed'])


def table(df, metric, order=None):
    methods = order or sorted(df.method.unique())
    hdr = '| Method | ' + ' | '.join(s for s, _ in SCEN) + ' |'
    lines = [hdr, '|' + '---|' * (len(SCEN) + 1)]
    for m in methods:
        sub = df[df.method == m]
        if len(sub) == 0:
            continue
        vals = [f'{sub[f(sub)][metric].mean():.3f}' if len(sub[f(sub)]) else '—'
                for _, f in SCEN]
        lines.append(f'| {m} | ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)


def main():
    out = []
    for dataset in ['Norman2019', 'ReplogleK562', 'Adamson2016']:
        df = load_all(dataset)
        if df is None:
            continue
        out.append(f'\n## {dataset}（官方 Systema，{df.seed.nunique()} seed）\n')
        for metric in METRICS:
            if metric not in df.columns:
                continue
            out.append(f'### {metric}\n')
            out.append(table(df, metric))
            out.append('')
    text = '\n'.join(out)
    with open(os.path.join(RES, 'SUMMARY_TABLES.md'), 'w') as f:
        f.write(text)
    print(text)

    # 显著性检验 (Norman, 2-gene)
    df = load_all('Norman2019')
    if df is not None:
        two = df[df.one_gene == '2-gene']
        print('\n## 显著性检验 (Wilcoxon signed-rank, 跨条件配对)\n')
        refs = [m for m in ['v26', 'v27w07', 'v27w05', 'prime_f_ens', 'gears'] if m in set(two.method)]
        base = 'v26' if 'v26' in refs else refs[0]
        for other in refs:
            if other == base:
                continue
            a = two[two.method == base].sort_values(['seed', 'condition'])
            b = two[two.method == other].sort_values(['seed', 'condition'])
            m = a.merge(b, on=['seed', 'condition'], suffixes=('_a', '_b'))
            for scen, mask in [('all', m.n_train_a >= 0), ('0-seen', m.n_train_a == 0),
                               ('1-seen', m.n_train_a == 1), ('2-seen', m.n_train_a == 2)]:
                mm = m[mask]
                if len(mm) < 5:
                    continue
                d = mm.corr_all_allpert_a - mm.corr_all_allpert_b
                try:
                    _, p = wilcoxon(d)
                except Exception:
                    p = np.nan
                print(f'{base} vs {other:12s} [{scen:6s}] n={len(mm):3d} '
                      f'Δ={d.mean():+.4f}  p={p:.2e}')


if __name__ == '__main__':
    main()

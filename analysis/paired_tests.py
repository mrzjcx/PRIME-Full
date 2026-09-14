"""配对显著性检验（CARE_COMPARISON.md §2 的表格）。

按 (seed, condition) 逐条件对齐后做 Wilcoxon 符号秩检验，避免把不同条件当独立样本。
用法: python3 analysis/paired_tests.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SRC = os.path.join(ROOT, 'results', 'dual_metrics_all.csv')
METRICS = ['corr_all_allpert', 'corr_20de_allpert', 'mse_20de']
SCENARIOS = [
    ('2-gene all', lambda d: d.one_gene == '2-gene'),
    ('0-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 0)),
    ('1-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 1)),
    ('2-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 2)),
    ('1-gene', lambda d: d.one_gene == '1-gene'),
]
PAIRS = [('pf_cm', 'gears'), ('pf_cm', 'additive'), ('pf_cm', 'v33'),
         ('pf_cm', 'pf_m'), ('pf_m', 'gears'), ('pf_m', 'additive'), ('pf_m', 'v33')]


def star(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 5e-2 else 'n.s.'


def main():
    d = pd.read_csv(SRC)
    print(f'数据: {os.path.relpath(SRC, ROOT)}  ({len(d)} 行, '
          f'{d.method.nunique()} 方法, seeds {sorted(d.seed.unique())})')
    for name, fn in SCENARIOS:
        sub = d[fn(d)]
        if not len(sub):
            continue
        print(f'\n===== {name} (n={len(sub) // d.method.nunique()} 条件/方法) =====')
        hdr = '  '.join(f'{m:>22s}' for m in METRICS)
        print(f'{"对比":<16s} {hdr}')
        for a, b in PAIRS:
            A = sub[sub.method == a].set_index(['seed', 'condition'])
            B = sub[sub.method == b].set_index(['seed', 'condition'])
            idx = A.index.intersection(B.index)
            if not len(idx):
                continue
            cells = []
            for m in METRICS:
                x, y = A.loc[idx, m].values, B.loc[idx, m].values
                diff = x - y
                p = wilcoxon(x, y).pvalue if len(set(diff)) > 1 else 1.0
                cells.append(f'{diff.mean():+.4f} p={p:.1e} {star(p):>4s}')
            print(f'{a + "−" + b:<16s} ' + '  '.join(f'{c:>22s}' for c in cells))


if __name__ == '__main__':
    main()

"""在任意切分上计算零参数基线（CRP / additive / CARE 检索）——用于与 PRIME-F1 同口径对比。

用法:
  python3 -u analysis/baselines_on_split.py --split-json prime/data/splits/norman2019_seed0_v2.json --seed 0
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prime.config import DATA_DIR, OUT_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402
from experiments.pruned_model import PrunedRetrievalModel  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = {'norman2019': os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad'),
      'dixitcombo': '/workspace/systema/data/DixitCombo/dixit_combo_{seed}.h5ad'}


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-json', default=None)
    ap.add_argument('--tag', default='base')
    args = ap.parse_args()

    ds = PertDataset(H5[args.dataset].format(seed=args.seed), seed=args.seed,
                     device='cpu', split_json=args.split_json)
    ctrl = ds.ctrl_mean('train')
    pert = ds.pert_centroid('train')
    _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
    bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
    tr = ds.split_mask('train')
    shared = np.stack([ds.adata.X[tr & (ds.conditions == c)].mean(0) - ctrl
                       for c in np.unique(ds.conditions[tr]) if c != 'ctrl']).mean(0)
    retrieval = PrunedRetrievalModel(ds, EMB, k=15, calib=True)

    te = ds.split_mask('test')
    rows = []
    for c in np.unique(ds.conditions[te]):
        if c == 'ctrl':
            continue
        m = te & (ds.conditions == c)
        if int(m.sum()) < 5:
            continue
        gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        dt = ds.adata.X[m].mean(0) - ctrl
        n = sum(1 for g in gs if valid[g])
        d_add = np.zeros(ds.n_hvg, np.float32)
        for g in gs:
            d_add = d_add + (bank[g] if valid[g] else shared)
        d_ret = retrieval.predict_condition(gs) - ctrl
        de20 = np.argsort(np.abs(dt))[-20:]
        for name, dh in (('CRP', shared), ('additive', d_add), ('retrieval', d_ret)):
            rows.append(dict(cond=c, kind='1-gene' if len(gs) == 1 else '2-gene', n=n, method=name,
                             corr_all=pc(dh, dt),
                             corr_all_allpert=pc(dh + (ctrl - pert), dt + ctrl - pert),
                             mse_20de=float(np.mean((dh[de20] - dt[de20]) ** 2))))
    df = pd.DataFrame(rows)
    tag = args.tag
    print(f'\n===== 零参数基线 | {args.dataset} seed{args.seed} | '
          f'{os.path.basename(args.split_json) if args.split_json else "原 Systema split"} =====')
    for lab, mm in [('2-gene all', df.kind == '2-gene'),
                    ('0-seen', (df.kind == '2-gene') & (df.n == 0)),
                    ('1-seen', (df.kind == '2-gene') & (df.n == 1)),
                    ('2-seen', (df.kind == '2-gene') & (df.n == 2)),
                    ('1-gene', df.kind == '1-gene')]:
        s = df[mm]
        if not len(s):
            continue
        for name in ('CRP', 'additive', 'retrieval'):
            g = s[s.method == name]
            print(f'  {lab:<11} {name:<10} n={len(g):>4}  corr_all_allpert={g.corr_all_allpert.mean():.4f}'
                  f'  mse_20de={g.mse_20de.mean():.4f}')
    df.to_csv(os.path.join(OUT_DIR, f'baselines_{args.dataset}_seed{args.seed}_{tag}.csv'), index=False)


if __name__ == '__main__':
    main()

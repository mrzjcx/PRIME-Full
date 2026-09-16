"""统一对比表：把任意方法的预测 CSV 放进同一套指标（Systema/传统/Mejia/判别性/scBIG 风格/分层）。

用法:
  python3 -u analysis/unified_table.py --methods fin_r4nointer_p1 gears v31 v33 pf_m additive \
      --seeds 0 1 2 --out results/unified_p1.csv
  python3 -u analysis/unified_table.py --methods fin_r4nointer_p2 ... --protocol v2
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy.stats import pearsonr  # noqa: E402
from prime.config import DATA_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402

H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')
SPLITS = os.path.join(ROOT, 'prime', 'data', 'splits')


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return 0.0 if a.std() < 1e-10 or b.std() < 1e-10 else float(pearsonr(a, b)[0])


def r2w(dt, dp):
    w = np.abs(dt)
    w = w / (w.sum() + 1e-16)
    bar = float((w * dt).sum())
    ss_tot = float((w * (dt - bar) ** 2).sum())
    return 0.0 if ss_tot < 1e-16 else 1.0 - float((w * (dt - dp) ** 2).sum()) / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--protocol', default='p1', choices=['p1', 'p2'])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        sj = (os.path.join(SPLITS, f'norman2019_seed{seed}_v2.json')
              if args.protocol == 'p2' else None)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu', split_json=sj)
        ctrl = ds.ctrl_mean('train')
        O_pert = ds.pert_centroid('train')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        te = ds.split_mask('test')
        conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        gt = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in conds}
        gt_mat = np.stack([gt[c] for c in conds])
        # 未见单基因条件上的 PDS（scBIG 口径：排除被扰动基因，L1 距离 rank）
        for meth in args.methods:
            f = os.path.join(ROOT, 'results', f'Norman2019_{seed}_{meth}_post-pred.csv')
            if not os.path.exists(f):
                print(f'  [skip] seed{seed} {meth}')
                continue
            P = pd.read_csv(f)
            gcol = [c for c in P.columns if c not in ('condition', 'n_train')]
            pred = {r[0]: np.asarray(r[1:], float) for r in P[['condition'] + gcol].values}
            keep = [c for c in conds if c in pred]
            for c in keep:
                p, g = pred[c], gt[c]
                gs = [x for x in c.split('+') if x != 'ctrl']
                gi = [ds.gene2idx[x] for x in gs]
                n_seen = sum(1 for x in gi if valid[x])
                dt, dp = g - ctrl, p - ctrl
                dtp, dpp = g - O_pert, p - O_pert
                de = np.argsort(np.abs(dt))[-20:]
                de_p = np.argsort(np.abs(dp))[-20:]
                gi_psd = [cond for cond in conds if cond in pred]
                # PDS
                mask = np.ones(len(g), bool)
                for x in gs:
                    if x in ds.gene2idx:
                        mask[ds.gene2idx[x]] = False
                sub_mat = np.stack([gt[cc] for cc in gi_psd])
                dists = np.abs(p[mask][None, :] - sub_mat[:, mask]).sum(1)
                rank_pds = int(np.where(np.argsort(dists) == gi_psd.index(c))[0][0]) + 1
                d_self = float(np.linalg.norm(p - g))
                rank_c = int((np.linalg.norm(gt_mat - g, axis=1) < d_self).sum())
                rows.append(dict(
                    seed=seed, method=meth, condition=c,
                    kind='1-gene' if len(gs) == 1 else '2-gene', n_seen=n_seen,
                    corr_all_allpert=pc(dtp, dpp), corr_20de_allpert=pc(dtp[de], dpp[de]),
                    mse_20de=float(np.mean((dtp[de] - dpp[de]) ** 2)),
                    corr_all=pc(dt, dp), corr_20de=pc(dt[de], dp[de]),
                    corr_20de_predDE=pc(dt[de_p], dp[de_p]),
                    r2w=r2w(dtp, dpp),
                    acc_delta=float((np.sign(dtp) == np.sign(dpp)).mean()),
                    L2=float(np.linalg.norm(g - p)), MSE=float(np.mean((g - p) ** 2)),
                    MAE=float(np.mean(np.abs(g - p))),
                    PDS=1 - (rank_pds - 1) / max(len(gi_psd) - 1, 1),
                    centroid_acc=float(rank_c == 0),
                    centroid_rank=rank_c / max(len(conds) - 1, 1)))
        del ds
        import gc
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    M = ['corr_all_allpert', 'corr_20de_allpert', 'mse_20de', 'corr_all', 'corr_20de',
         'corr_20de_predDE', 'r2w', 'acc_delta', 'PDS', 'L2', 'MSE', 'MAE',
         'centroid_acc', 'centroid_rank']
    print(f'\n===== 统一对比（协议 {args.protocol}，{len(args.seeds)} seeds 合并）=====')
    print(f'{"方法":<22} {"n":>4} ' + ' '.join(f'{m[:11]:>12}' for m in M))
    for meth, g in df.groupby('method'):
        print(f'{meth:<22} {len(g):>4} ' + ' '.join(f'{g[m].mean():>12.4f}' for m in M))
    print('\n--- 分层（corr_all_allpert / mse_20de / PDS）---')
    for lab, m in [('2-gene all', df.kind == '2-gene'), ('0-seen', (df.kind == '2-gene') & (df.n_seen == 0)),
                   ('1-seen', (df.kind == '2-gene') & (df.n_seen == 1)),
                   ('2-seen', (df.kind == '2-gene') & (df.n_seen == 2)), ('1-gene', df.kind == '1-gene')]:
        s = df[m]
        if not len(s):
            continue
        print(f'  [{lab}]')
        for meth, g in s.groupby('method'):
            print(f'    {meth:<20} n={len(g):>4}  corr_all_allpert={g.corr_all_allpert.mean():+.4f}  '
                  f'mse_20de={g.mse_20de.mean():.4f}  PDS={g.PDS.mean():.4f}  R²_w={g.r2w.mean():+.4f}')
    print(f'\n写出 {args.out}')


if __name__ == '__main__':
    main()

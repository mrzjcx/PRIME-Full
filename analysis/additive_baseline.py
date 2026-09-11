"""加性基线（Additive baseline）: Δ̂(g1+g2) = Δ_measured(g1) + Δ_measured(g2)

对未测基因回退到训练集全局平均 Δ（与 GEARS 论文中的 additive baseline 定义一致）。
用于说明: 检索通路在 2-seen 上是否仅等价于加性基线、以及 0-seen 上加性基线的失败程度。

用法: python3 analysis/additive_baseline.py --seed 0
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tag', default='additive')
args = ap.parse_args()

ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{args.seed}.h5ad',
                 seed=args.seed, device='cpu')
ctrl_mean = ds.ctrl_mean('train'); pert_mean = ds.pert_centroid('train')
_, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
valid = has_single
global_mean = bank[valid].mean(0)

train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]))
test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')]) if c != 'ctrl']
rows, gts, ntr = [], {}, {}
for c in test_conds:
    gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
    d_hat = sum(bank[g] if valid[g] else global_mean for g in gs)
    m = (ds.split == 'test') & (ds.conditions == c)
    gts[c] = ds.adata.X[m].mean(axis=0)
    ntr[c] = sum(1 for g in c.split('+') if g != 'ctrl'
                 and (f'{g}+ctrl' in train_conds or f'ctrl+{g}' in train_conds))
    rows.append([c, ntr[c]] + (ctrl_mean + d_hat).tolist())

cols = ['condition', 'n_train'] + list(ds.gene_names)
pd.DataFrame(rows, columns=cols).to_csv(
    os.path.join(RES, f'Norman2019_{args.seed}_{args.tag}_post-pred.csv'), index=False)
pd.DataFrame([[c, ntr[c]] + gts[c].tolist() for c in test_conds], columns=cols).to_csv(
    os.path.join(RES, f'Norman2019_{args.seed}_{args.tag}_post-gt.csv'), index=False)

recs = []
for r in rows:
    c = r[0]; pred = np.array(r[2:], float); gt = gts[c]
    def pc(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return 0.0 if np.std(a) < 1e-10 or np.std(b) < 1e-10 else float(pearsonr(a, b)[0])
    recs.append(dict(condition=c, n_train=r[1],
                     corr_all=pc(pred - ctrl_mean, gt - ctrl_mean),
                     corr_all_allpert=pc(pred - pert_mean, gt - pert_mean)))
edf = pd.DataFrame(recs)
two = edf[edf.n_train >= 0]
print(f'加性基线 (seed{args.seed}) 2-gene corr_all_allpert:')
for n in [None, 0, 1, 2]:
    sub = two if n is None else two[two.n_train == n]
    print(f'  {"all" if n is None else str(n)+"-seen":8s}: {sub.corr_all_allpert.mean():+.3f} (n={len(sub)})')

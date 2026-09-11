"""探究 2: 0-seen 条件级分数的来源（严格对齐官方 42 条条件口径）

关键区分（修正前一次诊断的口径错误）:
  * 基因级相关（预测 vs 真值的 5045 维响应向量）会被"共同响应程序"主导 → 任何通用 Δ 都能拿 0.99
  * 条件级相关（跨 42 条 0-seen 条件，逐条件算 Pearson 再平均）= 论文口径 → 通用 Δ 无区分度

本脚本在**条件级**口径下做 4 个对照:
  R  real     : 检索通路（STRING+GO 邻居检索 + Ridge 回退 + 嵌入 kNN + 交互项）
  A  randgene : 对每条 0-seen 条件的**每个未知基因**，随机挑一个已测基因的 Δ 代替
                → 若 A ≈ R，说明分数与"用哪个基因的响应"无关（只是通用响应程序）
  B  hubmatch : 随机对照但按 STRING 度数分层匹配（排除"度/表达量"混杂）
  O  oracle   : 用该基因在**整个数据集**内的自身单基因测量（= 该基因真实响应，协议外上界）
                → 说明"如果这基因真被量过，能到多少"，用于判断 0-seen 任务本身的可解性

用法: python3 audit_probe/why_0seen_v2.py --seeds 0 1 2 [--pred-tag v31]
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
from scipy.stats import pearsonr

from prime.config import DATA_DIR
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--pred-tag', default='v31')
ap.add_argument('--n-rand', type=int, default=20)
ap.add_argument('--out', default='results/why_0seen_v2.csv')
args = ap.parse_args()

rows = []
per_cond = []
for seed in args.seeds:
    ds = PertDataset(os.path.join(DATA_DIR, 'norman2019', f'norman2019_{seed}.h5ad'),
                     seed=seed, device='cpu')
    N, No = ds.n_genes, ds.n_hvg
    ctrl_mean = ds.ctrl_mean('train')
    pert_mean = ds.pert_centroid('train')
    _, has_single, delta = ds.single_gene_stats(k_sparse=100)
    bank = np.nan_to_num(delta, nan=0.).astype(np.float32)
    meas = np.where(has_single)[0]
    gmean = bank[meas].mean(0)
    tr, te = ds.split_mask('train'), ds.split_mask('test')
    trc = set(np.unique(ds.conditions[tr]).tolist())
    zc = [c for c in np.unique(ds.conditions[te])
          if len([g for g in c.split('+') if g != 'ctrl']) == 2
          and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]

    def own_response(gidx):
        """该基因在整个数据集内的自身单基因测量（细胞数加权）。"""
        acc = np.zeros(No)
        w = 0
        for cond in np.unique(ds.conditions):
            gs = [g for g in cond.split('+') if g != 'ctrl']
            if len(gs) != 1 or ds.gene2idx[gs[0]] != gidx:
                continue
            cm = (~ds.control) & (ds.conditions == cond)
            n = int(cm.sum())
            if n < 5:
                continue
            acc += (ds.adata.X[cm].mean(0) - ctrl_mean) * n
            w += n
        return (acc / w).astype(np.float32) if w else None

    # 度数（用于 hubmatch）
    import glob
    import torch
    deg = None
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
        if f'_{N}_' in os.path.basename(c):
            ei, _ = torch.load(c)
            deg = np.zeros(N, int)
            for i in ei[0].numpy():
                deg[i] += 1
            break

    rng = np.random.RandomState(4242)
    acc = {k: [] for k in ['real', 'randgene', 'hubmatch', 'oracle', 'gmean']}
    for c in zc:
        gids = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        m = te & (ds.conditions == c)
        G = ds.adata.X[m].mean(0)
        gt = G - pert_mean

        def sc(P):
            a, b = P - pert_mean, gt
            return pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0

        # real
        f = os.path.join(ROOT, 'results', f'Norman2019_{seed}_{args.pred_tag}_post-pred.csv')
        if os.path.exists(f):
            p = pd.read_csv(f)
            cols = [x for x in p.columns if x not in ('condition', 'n_train')]
            i = list(p['condition']).index(c)
            acc['real'].append(sc(p[cols].values[i]))
        # gmean：两条链都用全局均值（= 该条件 0-seen 的零知识基线）
        acc['gmean'].append(sc(ctrl_mean + 2 * gmean))
        # randgene / hubmatch
        rr, hh = [], []
        for _ in range(args.n_rand):
            picks = []
            for g in gids:
                if deg is not None:
                    near = [v for v in meas if abs(int(deg[v]) - int(deg[g])) <= max(3, int(0.2 * max(deg[g], 1)))]
                    pool = near if len(near) >= 5 else list(meas)
                else:
                    pool = list(meas)
                picks.append(rng.choice(pool))
            rr.append(sc(ctrl_mean + bank[picks].sum(0)))
            picks2 = [rng.choice(meas) for _ in gids]
            hh.append(sc(ctrl_mean + bank[picks2].sum(0)))
        acc['randgene'].append(float(np.mean(rr)))
        acc['hubmatch'].append(float(np.mean(hh)))
        # oracle: 用基因自身真实响应
        own = [own_response(g) for g in gids]
        if all(o is not None for o in own):
            acc['oracle'].append(sc(ctrl_mean + np.sum(own, 0)))
        per_cond.append(dict(seed=seed, condition=c, **{k: (v[-1] if v else np.nan) for k, v in acc.items()}))
    summ = {k: (float(np.mean(v)) if v else np.nan) for k, v in acc.items()}
    rows.append(dict(seed=seed, n_0seen=len(zc), **summ))
    print(f'seed{seed} (n={len(zc)}): real={summ["real"]:.4f} randgene={summ["randgene"]:.4f} '
          f'hubmatch={summ["hubmatch"]:.4f} gmean={summ["gmean"]:.4f} oracle={summ["oracle"]:.4f}', flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, args.out), index=False)
pd.DataFrame(per_cond).to_csv(os.path.join(ROOT, args.out.replace('.csv', '_per_condition.csv')), index=False)
w = df.n_0seen.values
print('\n=== 3-seed 池化（按条件数加权）===')
for k in ['real', 'randgene', 'hubmatch', 'gmean', 'oracle']:
    print(f'  {k:9s} {np.average(df[k].fillna(0), weights=w):.4f}')
print(f'保存: {args.out}')

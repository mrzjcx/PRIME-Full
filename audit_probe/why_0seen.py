"""探究: 0-seen 条件的高分从何而来？（只读诊断）

三个分解:
  D1 "基因自身被表征"假说: 0-seen 测试基因自身有无高质量单基因测量？
     若有 → 该基因的响应其实"已知"，只是被 split 藏起来；检索库里的邻居响应
     与它高度相关就不奇怪。用"邻居响应 vs 该基因自身响应(数据集内)"的余弦量化。
  D2 通用先验贡献: 0-seen 条件真实 Δ 与"全局平均 Δ"的相关；以及
     预测 Δ 与"全局平均 Δ"的相关 —— 若后者很高，说明预测主要是通用先验。
  D3 条件特异性贡献: 把预测在某条件内做基因级中心化后，看还剩多少相关
     （0-seen 条件只有 42 条，n 小，仅作描述）。

用法: python3 audit_probe/why_0seen.py --seeds 0 1 2
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scipy.stats import pearsonr

from prime.config import DATA_DIR
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--tag', default='v31', help='用于 D2/D3 的预测 CSV')
ap.add_argument('--out', default='results/why_0seen.csv')
args = ap.parse_args()

rows = []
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
    gn = gmean / (np.linalg.norm(gmean) + 1e-9)

    tr, te = ds.split_mask('train'), ds.split_mask('test')
    trc = set(np.unique(ds.conditions[tr]).tolist())
    # 每个基因在**整个数据集**内的单基因测量（跨 split 平均），用于 D1
    def any_split_single(gidx):
        acc = np.zeros(No); w = 0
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

    zc = [c for c in np.unique(ds.conditions[te])
          if len([g for g in c.split('+') if g != 'ctrl']) == 2
          and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
    # ── D1: 0-seen 测试基因自身在其他 split 有测量吗？其响应与"库"的关系
    d1 = []
    for c in zc:
        for gname in [g for g in c.split('+') if g != 'ctrl']:
            gidx = ds.gene2idx[gname]
            own = any_split_single(gidx)
            if own is None:
                continue
            own_n = own / (np.linalg.norm(own) + 1e-9)
            d1.append(dict(gene=gname, cos_to_gmean=float(own_n @ gn)))
    # ── 真值 Δ 与全局均值的关系
    G, P = [], []
    for c in zc:
        m = te & (ds.conditions == c)
        G.append(ds.adata.X[m].mean(0) - ctrl_mean)
    G = np.stack(G)
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
    cos_gt_gmean = float(np.mean(Gn @ gn))

    # ── D2/D3: 用存盘预测
    f = os.path.join(ROOT, 'results', f'Norman2019_{seed}_{args.tag}_post-pred.csv')
    cos_pred_gmean = r_within = None
    if os.path.exists(f):
        p = pd.read_csv(f)
        cols = [c for c in p.columns if c not in ('condition', 'n_train')]
        idx = [list(p['condition']).index(c) for c in zc]
        P = p[cols].values[idx] - pert_mean[None, :]
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        cos_pred_gmean = float(np.mean(Pn @ gn))
        # 条件内去均值后（去掉"通用先验"这一维），逐条件相关还剩多少
        rs = []
        for i, c in enumerate(zc):
            a = P[i] - P[i].mean()
            b = G[i] - G[i].mean()
            if np.std(a) > 1e-9 and np.std(b) > 1e-9:
                rs.append(pearsonr(a, b)[0])
        r_within = float(np.mean(rs))
    rows.append(dict(seed=seed, n_0seen=len(zc),
                     gene_cos_own_to_gmean=float(np.mean([x['cos_to_gmean'] for x in d1])),
                     gt_cos_to_gmean=cos_gt_gmean,
                     pred_cos_to_gmean=cos_pred_gmean,
                     corr_after_removing_gmean=r_within))
    print(f'seed{seed}: 0-seen {len(zc)} 条 | 测试基因自身响应与全局均值Δ余弦='
          f'{rows[-1]["gene_cos_own_to_gmean"]:.3f} | 真值Δ与全局均值余弦={cos_gt_gmean:.3f} | '
          f'预测Δ与全局均值余弦={cos_pred_gmean if cos_pred_gmean is None else round(cos_pred_gmean,3)} | '
          f'去通用分量后相关={r_within if r_within is None else round(r_within,3)}', flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, args.out), index=False)
print('\n' + df.mean(numeric_only=True).round(4).to_string())
print(f'保存: {args.out}')

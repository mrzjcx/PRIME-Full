"""审计 4（决定性对照）: 检索通路 vs 零知识基线（全局均值 Δ）
对每个 0-seen 基因: Δ̂ = mean(所有已测基因的 Δ)（不使用任何图/相似度/描述符）。
与文档报告的真实 v31 0-seen 分数对比。
"""
import os, sys, warnings, glob, numpy as np, torch, h5py
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

REPORTED = {0: 0.350, 1: None, 2: None}   # 官方表 3-seed 平均 0.348
for seed in [0, 1, 2]:
    ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_{seed}.h5ad', seed=seed, device='cpu')
    N, No = ds.n_genes, ds.n_hvg
    _, valid, delta = ds.single_gene_stats(k_sparse=100)
    B = np.nan_to_num(delta, nan=0.).astype(np.float32); M = np.where(valid)[0]
    ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
    tr, te = ds.split_mask('train'), ds.split_mask('test')
    trc = set(np.unique(ds.conditions[tr]).tolist())
    ZC = [c for c in np.unique(ds.conditions[te])
          if len([g for g in c.split('+') if g != 'ctrl']) == 2
          and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
    gmean = B[M].mean(0)                      # 零知识: 全部已测基因的平均响应
    def sc(dh):
        rs = []
        for c in ZC:
            gi = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
            P = ctrl + dh[gi].sum(0); m = te & (ds.conditions == c); G = ds.adata.X[m].mean(0)
            rs.append(pearsonr(P - pert, G - pert)[0])
        return float(np.mean(rs))
    zero = np.zeros((N, No), np.float32)
    zero[:] = gmean[None, :]
    # 文档报告的 v31 预测（真实通路）
    import pandas as pd
    f = f'results/Norman2019_{seed}_v31_post-pred.csv'
    real = None
    if os.path.exists(f):
        p = pd.read_csv(f); cols = [c for c in p.columns if c not in ('condition', 'n_train')]
        idx = [list(p['condition']).index(c) for c in ZC]
        P31 = p[cols].values[idx]
        rs = [pearsonr(P31[i] - pert, ds.adata.X[(te) & (ds.conditions == c)].mean(0) - pert)[0]
              for i, c in enumerate(ZC)]
        real = float(np.mean(rs))
    print(f'seed{seed}: 0-seen n={len(ZC)}  |  零知识"全局均值Δ"基线 = {sc(zero):.4f}'
          f'  |  v31 检索通路(文件) = {real if real is None else round(real,4)}', flush=True)

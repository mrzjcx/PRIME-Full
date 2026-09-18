"""CARE 公式算例：在 0/1/2-seen 各取一条真实条件，逐符号打印计算过程。

用法: python3 -u analysis/care_worked_example.py --seed 0
"""
import argparse
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prime.config import DATA_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')
K, POWER = 15, 3.0


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return 0.0 if a.std() < 1e-10 or b.std() < 1e-10 else float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import h5py
    ds = PertDataset(H5.format(seed=args.seed), seed=args.seed, device='cpu')
    ctrl = ds.ctrl_mean('train')
    O_pert = ds.pert_centroid('train')
    _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
    bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
    names = list(ds.ext_gene_names)

    # ── 先验知识：STRING node2vec 嵌入 ──
    E = np.zeros((ds.n_genes, 64), np.float32)
    with h5py.File(EMB, 'r') as f:
        for i, g in enumerate(names):
            if g in f:
                E[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
    no_emb = np.linalg.norm(E, axis=1) < 1e-9
    Es = (E - E.mean(0, keepdims=True)) / (E.std(0, keepdims=True) + 1e-6)
    Es[no_emb] = 0.0                       # ★ 必须在 z-score 之后清零
    En = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-9)
    meas = np.where(valid)[0]
    gmean = bank[meas].mean(0)

    print(f'=== CARE 算例 | Norman2019 seed{args.seed} | P1(Systema) 划分 ===')
    print(f'先验知识: STRING node2vec 嵌入覆盖 {int((~no_emb).sum())}/{ds.n_genes} '
          f'= {(~no_emb).mean():.1%}')
    print(f'响应库 |B| = {len(meas)} 基因（训练集有单基因扰动的基因）')
    print(f'基因轴 n_out = {ds.n_hvg}\n')

    # ── 按分层找代表条件 ──
    te = ds.split_mask('test')
    conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
    by = {0: None, 1: None, 2: None}
    for c in conds:
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2:
            continue
        gi = [ds.gene2idx[g] for g in gs]
        n = sum(int(valid[x]) for x in gi)
        if by[n] is None:
            by[n] = (c, gi)
    for n in (0, 1, 2):
        if by[n] is None:
            continue
        c, gi = by[n]
        gs = [g for g in c.split('+') if g != 'ctrl']
        truth = ds.adata.X[te & (ds.conditions == c)].mean(0) - ctrl
        print('=' * 78)
        print(f'### {n}-SEEN 条件: {c}   (n_seen={n})')
        print('=' * 78)
        dhat = np.zeros(ds.n_hvg, np.float32)
        for g, gname in zip(gi, gs):
            if valid[g]:
                print(f'  δ̂({gname}) = Δ_{gname}   ← 分支1: 已测，直接查表')
                print(f'      ‖Δ‖={np.linalg.norm(bank[g]):.4f}, '
                      f'前5基因值 {np.round(bank[g][:5], 4).tolist()}')
                dhat = dhat + bank[g]
                continue
            if no_emb[g]:
                print(f'  δ̂({gname}) = Δ̄_B   ← 分支3: 无嵌入 → 全局均值兜底')
                dhat = dhat + gmean
                continue
            sim = En[meas] @ En[g]
            top = np.argsort(-sim)[:K]
            w = np.clip(sim[top], 0, None) ** POWER
            w = w / w.sum()
            print(f'  δ̂({gname}) = Σ_j ω_j Δ_j / Σ_j ω_j   ← 分支2: kNN 检索'
                  f'  (k={K}, power={POWER})')
            print(f'      cos 范围: max={sim[top][0]:.4f}, min={sim[top][-1]:.4f}, '
                  f'正相似邻居数={int((sim > 0).sum())}')
            print(f'      {"邻居基因":<14}{"cos":>9}{"ω_j":>10}{"‖Δ_j‖":>10}')
            for t, j in enumerate(top[:6]):
                print(f'      {names[meas[j]]:<14}{sim[j]:>9.4f}{w[t]:>10.4f}'
                      f'{np.linalg.norm(bank[meas[j]]):>10.4f}')
            others = len(top) - 6
            print(f'      … 其余 {others} 个邻居合计权重 {w[6:].sum():.4f}')
            d = (bank[meas[top]] * w[:, None]).sum(0)
            print(f'      → δ̂ 的 ‖·‖ = {np.linalg.norm(d):.4f}'
                  f'（{len(top)} 个已测响应的凸组合）')
            dhat = dhat + d
        print(f'  ── 条件级 Δ̂ = Σ δ̂_g   ‖Δ̂‖ = {np.linalg.norm(dhat):.4f}')
        for lab, ref in (('corr_all_allpert (O_pert 参考)',
                          pc(dhat + (ctrl - O_pert), truth + ctrl - O_pert)),
                         ('corr_all (ctrl 参考)', pc(dhat, truth))):
            print(f'     {lab:<32} = {ref:+.4f}')
        print()

    print('说明: 分支1（已测）在 2-seen 下使 CARE 与 additive 基线**完全等价**；')
    print('      CARE 的全部差异只出现在含"未测基因"的条件里（即 0-seen / 1-seen）。')
    del ds


if __name__ == '__main__':
    main()

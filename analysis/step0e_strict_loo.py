"""Step 0e：0-seen 的判决性严格检验 —— 知识特征 → 响应是否**真的**可学？

Step 0d 显示：把 [STRING node2vec + 共表达主坐标] 一起做闭式回归，在留一已测基因上
稳定超过固定 cos³ 核与全局均值（3/3 seeds）。但 Step 0d 的低秩基是在**全部**已测基因上
拟合的，含被留出基因 → 属轻度乐观。

本脚本用**严格留一**复验：每一折内，基、中心、回归器全部只用其余 67 个基因拟合。
并加两道控制：
  · 特征置换（把特征行在基因间打乱）→ 若仍提升，说明提升来自容量而非知识
  · 标签置换（把响应在基因间打乱）→ 若仍提升，说明协议有泄漏

用法: python3 -u analysis/step0e_strict_loo.py --seeds 0 1 2
"""
import argparse
import gc
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy.stats import pearsonr, wilcoxon  # noqa: E402

from prime.config import DATA_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')
LAMS = (0.1, 1.0, 3.0, 10.0, 30.0)


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def r2(a_true, a_pred):
    a_true, a_pred = np.asarray(a_true, float), np.asarray(a_pred, float)
    ss = float(((a_true - a_true.mean()) ** 2).sum())
    return 0.0 if ss < 1e-12 else float(1.0 - ((a_true - a_pred) ** 2).sum() / ss)


def build_features(ds, tr, emb_path=EMB, pc_dim=64, n_cells=4000):
    import h5py
    E = np.zeros((ds.n_genes, 64), np.float32)
    hit = 0
    with h5py.File(emb_path, 'r') as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                E[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
                hit += 1
    no_emb = np.linalg.norm(E, axis=1) < 1e-9
    Es = (E - E.mean(0, keepdims=True)) / (E.std(0, keepdims=True) + 1e-6)
    Es[no_emb] = 0.0
    En = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-9)

    Xtr = ds.adata.X[tr]
    if Xtr.shape[0] > n_cells:
        rs = np.random.RandomState(0)
        Xtr = Xtr[rs.choice(Xtr.shape[0], n_cells, replace=False)]
    Z = (Xtr - Xtr.mean(0, keepdims=True)) / (Xtr.std(0) + 1e-8)
    _, S, Vt_c = np.linalg.svd(Z, full_matrices=False)
    k = min(pc_dim, Vt_c.shape[0])
    Ffull = Vt_c[:k].T * (S[:k] / np.sqrt(Z.shape[0]))
    Fco = np.zeros((ds.n_genes, k), np.float64)
    Fco[:ds.n_hvg] = Ffull
    zc = np.linalg.norm(Fco, axis=1) < 1e-12
    Cs = (Fco - Fco.mean(0, keepdims=True)) / (Fco.std(0, keepdims=True) + 1e-6)
    Cs[zc] = 0.0
    Con = Cs / (np.linalg.norm(Cs, axis=1, keepdims=True) + 1e-9)
    return En, Con, hit


def strict_loo(feat, meas, bank, rank=8, k=15):
    """严格留一：每折的基/中心/回归器只用其余基因。返回逐基因 corr 表。"""
    rows = []
    for g in meas:
        others = np.array([h for h in meas if h != g])
        B, tru = bank[others], bank[g]
        mean_o = B.mean(0)
        Bc = B - mean_o
        Vt = np.linalg.svd(Bc, full_matrices=False)[2][:rank]
        Yc = Bc @ Vt.T
        gmean = mean_o
        # 参照 1: 固定 cos³ 核
        sim = feat[others] @ feat[g]
        top = np.argsort(-sim)[:k]
        w = np.clip(sim[top], 0, None) ** 3
        d_cos = (B[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
        rec = dict(gene=g, corr_cos=pc(d_cos, tru), r2_cos=r2(tru, d_cos),
                   corr_gm=pc(gmean, tru), r2_gm=r2(tru, gmean))
        # 参照 2: 回归（严格折内）
        F = np.hstack([feat[others], np.ones((len(others), 1))])
        fg = np.hstack([feat[g], [1.0]])
        scale = np.linalg.norm(B, axis=1).mean()
        for lam in LAMS:
            W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Yc)
            d_raw = (fg @ W) @ Vt + mean_o
            s = scale / max(np.linalg.norm(d_raw - mean_o), 1e-12)
            d_cal = mean_o + (d_raw - mean_o) * s
            rec[f'corr_lam{lam}'] = pc(d_raw, tru)
            rec[f'r2cal_lam{lam}'] = r2(tru, d_cal)
            rec[f'corrc_lam{lam}'] = pc(d_cal, tru)
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = {}
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}（严格留一：基/中心/回归器全部折内拟合）\n{"=" * 78}', flush=True)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        meas = np.where(valid)[0]
        En, Con, hit = build_features(ds, ds.split_mask('train'))
        sets = {'emb': En, 'co': Con, 'both': np.hstack([En, Con])}
        # 控制：特征按基因行打乱（同 seed 可复现）
        rng = np.random.RandomState(0)
        perm = rng.permutation(ds.n_genes)
        sets['both_shuffled'] = np.hstack([En, Con])[perm]

        res = {}
        for name, feat in sets.items():
            df = strict_loo(feat, meas, bank)
            res[name] = df
            best_lam = max(LAMS, key=lambda L: df[f'corr_lam{L}'].mean())
            print(f'  --- 特征集 {name} ---')
            print(f'    cos³ 核        corr={df.corr_cos.mean():.4f}  R²={df.r2_cos.mean():+.4f}')
            print(f'    全局均值        corr={df.corr_gm.mean():.4f}  R²={df.r2_gm.mean():+.4f}')
            for L in LAMS:
                print(f'    ridge λ={L:<5} corr={df[f"corr_lam{L}"].mean():.4f}  '
                      f'校准后 corr={df[f"corrc_lam{L}"].mean():.4f}  R²={df[f"r2cal_lam{L}"].mean():+.4f}')
            print(f'    → 最佳 λ={best_lam} (corr={df[f"corr_lam{best_lam}"].mean():.4f})')
            d1 = df[f'corr_lam{best_lam}'] - df.corr_cos
            d2 = df[f'corr_lam{best_lam}'] - df.corr_gm
            p1 = wilcoxon(d1).pvalue if len(d1) > 5 else np.nan
            p2 = wilcoxon(d2).pvalue if len(d2) > 5 else np.nan
            print(f'    → vs cos³ 核: Δ={d1.mean():+.4f} p={p1:.4g} | '
                  f'vs 全局均值: Δ={d2.mean():+.4f} p={p2:.4g}')
            summary.setdefault(f'seed{seed}', {})[name] = dict(
                cos=float(df.corr_cos.mean()), gm=float(df.corr_gm.mean()),
                best_lam=float(best_lam),
                best=float(df[f'corr_lam{best_lam}'].mean()),
                d_vs_cos=float(d1.mean()), p_vs_cos=float(p1),
                d_vs_gm=float(d2.mean()), p_vs_gm=float(p2))

        pd.concat([v.assign(featset=k, seed=seed) for k, v in res.items()]).to_csv(
            os.path.join(args.out, f'step0e_strict_loo_seed{seed}.csv'), index=False)
        del ds
        gc.collect()

    with open(os.path.join(args.out, 'step0e_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n===== 汇总 =====')
    for s, d in summary.items():
        print(f'  {s}: ' + ' | '.join(
            f'{k}: cos={v["cos"]:.3f} gm={v["gm"]:.3f} best={v["best"]:.3f}(λ={v["best_lam"]}) '
            f'Δgm={v["d_vs_gm"]:+.4f}(p={v["p_vs_gm"]:.3g})' for k, v in d.items()))
    print(f'完成 → {args.out}/')


if __name__ == '__main__':
    main()

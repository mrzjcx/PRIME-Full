"""Step 0b：对 M3 / M4 的严格化复验（只读，train-only）。

M3 判负（线性嵌入回归 ≪ cos³ 核 ≈ 全局均值），但 oracle 单邻居 = 0.64 说明**存在**
可迁移结构，只是固定 STRING 嵌入找不到它。故复验：把输出头限制到低秩子空间
（M2 实测 r≈8）后，知识→响应是否变得可学？

M4 初版 CV 的 SVD 基是在**全部**训练组合上拟合的（含被留出的那条），属轻度乐观。
本脚本在每折内**重新拟合基**，给出严格 CV 数字。

用法: python3 -u analysis/step0b_refine.py --seeds 0 1 2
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


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def r2(a_true, a_pred):
    a_true, a_pred = np.asarray(a_true, float), np.asarray(a_pred, float)
    ss = float(((a_true - a_true.mean()) ** 2).sum())
    return 0.0 if ss < 1e-12 else float(1.0 - ((a_true - a_pred) ** 2).sum() / ss)


def load_emb(ds):
    import h5py
    X = np.zeros((ds.n_genes, 64), np.float32)
    hit = 0
    with h5py.File(EMB, 'r') as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                X[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
                hit += 1
    no_emb = np.linalg.norm(X, axis=1) < 1e-9
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xs[no_emb] = 0.0
    return Xs, Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9), no_emb, hit


def m3b(ds, valid, bank, r_basis=8, k=15, power=3.0):
    Xs, Xn, no_emb, hit = load_emb(ds)
    meas = np.array([g for g in np.where(valid)[0] if not no_emb[g]])
    # 响应低秩基：只用**已测基因**的响应拟合（无标签泄漏，只用于降维）
    Bm = bank[meas]
    Vt = np.linalg.svd(Bm - Bm.mean(0, keepdims=True), full_matrices=False)[2][:r_basis]
    rows = []
    for g in meas:
        others = np.array([h for h in meas if h != g])
        B, tru = bank[others], bank[g]
        gmean = B.mean(0)
        sim = Xn[others] @ Xn[g]
        top = np.argsort(-sim)[:k]
        w = np.clip(sim[top], 0, None) ** power
        d_cos = (B[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
        # 低秩输出头：ridge(嵌入 → r 维系数)
        F = np.hstack([Xs[others], np.ones((len(others), 1), np.float32)])
        Y = (B - B.mean(0, keepdims=True)) @ Vt.T
        base = dict(gene=ds.ext_gene_names[g],
                    corr_cos=pc(d_cos, tru), r2_cos=r2(tru, d_cos),
                    corr_gm=pc(gmean, tru), r2_gm=r2(tru, gmean))
        for lam in (0.1, 1.0, 10.0, 100.0):
            W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y)
            c = np.hstack([Xs[g], [1.0]]) @ W
            d_lr = c @ Vt + B.mean(0)
            rows.append(dict(base, lam=lam, corr_lr=pc(d_lr, tru), r2_lr=r2(tru, d_lr)))
    df = pd.DataFrame(rows)
    print(f'\n===== M3b 低秩输出头留一已测基因（n={len(meas)}，r={r_basis}，嵌入命中 {hit}）=====')
    base = df[df.lam == 0.1]
    print(f'  {"方法":<22} {"mean corr":>10} {"median corr":>12} {"mean R²":>9}')
    print(f'  {"cos³ 核(CARE)":<22} {base.corr_cos.mean():>10.4f} {base.corr_cos.median():>12.4f} {base.r2_cos.mean():>9.4f}')
    print(f'  {"全局均值":<22} {base.corr_gm.mean():>10.4f} {base.corr_gm.median():>12.4f} {base.r2_gm.mean():>9.4f}')
    for lam in (0.1, 1.0, 10.0, 100.0):
        s = df[df.lam == lam]
        print(f'  {"低秩 ridge λ=" + str(lam):<22} {s.corr_lr.mean():>10.4f} '
              f'{s.corr_lr.median():>12.4f} {s.r2_lr.mean():>9.4f}')
    best = max((0.1, 1.0, 10.0, 100.0), key=lambda L: df[df.lam == L].corr_lr.mean())
    d = df[df.lam == best].corr_lr - df[df.lam == best].corr_cos
    p = wilcoxon(d).pvalue if len(d) > 5 else np.nan
    print(f'  → 最佳 λ={best}: vs cos³ 核 Δcorr={d.mean():+.4f} p={p:.4g}')
    return df


def m4b(ds, ctrl, valid, bank, tr, te):
    """严格 CV：每折内重新拟合 SVD 基（基与回归器都不看被留出的那条组合）。"""
    def collect(mask):
        out = []
        for c in np.unique(ds.conditions[mask]):
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) != 2:
                continue
            gi = [ds.gene2idx[g] for g in gs]
            if not all(valid[x] for x in gi):
                continue
            cm = mask & (ds.conditions == c)
            if int(cm.sum()) < 5:
                continue
            out.append((ds.adata.X[cm].mean(axis=0) - ctrl, bank[gi[0]], bank[gi[1]]))
        return out

    trs = collect(tr)
    print(f'\n===== M4b 交互项严格 CV（每折重拟合基，n_train={len(trs)}）=====')
    if len(trs) < 12:
        print('  组合数不足，跳过')
        return None

    F_list, I_list, A12_list = [], [], []
    for d12, d1, d2 in trs:
        add = d1 + d2
        F_list.append([np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-12),
                       np.linalg.norm(add), np.linalg.norm(d1), np.linalg.norm(d2)])
        I_list.append(d12 - add)
        A12_list.append(d12)
    F = np.hstack([np.asarray(F_list, np.float64), np.ones((len(trs), 1))])
    truth = np.stack(I_list)
    pred = np.zeros_like(truth)
    for i in range(len(trs)):
        m = np.arange(len(trs)) != i
        A12 = np.stack([A12_list[j] for j in np.where(m)[0]])
        A12 = A12 - A12.mean(0, keepdims=True)
        Vt = np.linalg.svd(A12, full_matrices=False)[2][:10]      # 折内基
        Y = np.stack([I_list[j] for j in np.where(m)[0]]) @ Vt.T
        lam = 1.0
        W = np.linalg.solve(F[m].T @ F[m] + lam * np.eye(F.shape[1]), F[m].T @ Y)
        pred[i] = (F[i] @ W) @ Vt

    r2_zero = r2(truth.ravel(), np.zeros_like(truth).ravel())
    per = [pc(pred[i], truth[i]) for i in range(len(truth))]
    print(f'  R²(严格 CV) = {r2(truth.ravel(), pred.ravel()):+.4f}   '
          f'corr = {pc(truth.ravel(), pred.ravel()):+.4f}   R²(I≡0) = {r2_zero:+.4f}')
    print(f'  逐条件 corr: mean={np.mean(per):+.4f}  median={np.median(per):+.4f}  '
          f'正比例={np.mean(np.array(per) > 0):.3f}')
    return dict(r2=r2(truth.ravel(), pred.ravel()),
                corr=pc(truth.ravel(), pred.ravel()), per_mean=float(np.mean(per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}\n{"=" * 78}', flush=True)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        d3 = m3b(ds, valid, bank)
        d3.to_csv(os.path.join(args.out, f'm3b_lowrank_seed{seed}.csv'), index=False)
        d4 = m4b(ds, ctrl, valid, bank, ds.split_mask('train'), ds.split_mask('test'))
        base = d3[d3.lam == d3.lam.min()]
        summary[f'seed{seed}'] = dict(
            m3b_cos_corr=float(base.corr_cos.mean()),
            m3b_gm_corr=float(base.corr_gm.mean()),
            m3b_best_lowrank_corr=float(d3.groupby('lam').corr_lr.mean().max()),
            m4b=d4)
        del ds, d3
        gc.collect()
    with open(os.path.join(args.out, 'step0b_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n完成 → {args.out}/')


if __name__ == '__main__':
    main()

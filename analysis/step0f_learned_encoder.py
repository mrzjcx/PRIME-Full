"""Step 0f：把"学习式知识编码"接到条件级预测上（train 拟合 → test 应用，无泄漏）。

Step 0e 已证（严格留一 + 特征置换负对照通过）：
  ridge([STRING node2vec, 共表达主坐标] → 响应 rank-8 系数) 在未见基因上
  corr 0.486/0.463/0.517，显著高于固定 cos³ 核(0.464/0.451/0.495)与全局均值(0.457/0.428/0.479)。

本脚本回答：**这个增益能否传导到条件级指标？**
  对每个测试条件：Δ̂ = Σ_g δ̂_g，其中未见基因的 δ̂ 分别取
    (a) 全局均值（= additive 基线）
    (b) CARE 检索（kNN + cos³ + 幅度校准）
    (c) 学习式编码（本脚本，λ 由 68 个已测基因上的内部留一选择）
    (d) 混合：w·学习式 + (1-w)·检索
  指标：corr_all_allpert（Systema）/ corr_all / mse_20de，按 0-seen / 1-seen / 1-gene 分层。

全部只用训练集：响应库、特征、λ 选择、幅度校准目标；测试真值仅用于评估。
用法: python3 -u analysis/step0f_learned_encoder.py --seeds 0 1 2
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

from scipy.stats import pearsonr  # noqa: E402

from prime.config import DATA_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')
LAMS = (0.3, 1.0, 3.0, 10.0, 30.0)


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def build_features(ds, tr, pc_dim=64, n_cells=4000):
    import h5py
    E = np.zeros((ds.n_genes, 64), np.float32)
    with h5py.File(EMB, 'r') as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                E[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
    no_emb = np.linalg.norm(E, axis=1) < 1e-9
    Es = (E - E.mean(0, keepdims=True)) / (E.std(0, keepdims=True) + 1e-6)
    Es[no_emb] = 0.0
    En = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-9)

    Xtr = ds.adata.X[tr]
    if Xtr.shape[0] > n_cells:
        Xtr = Xtr[np.random.RandomState(0).choice(Xtr.shape[0], n_cells, replace=False)]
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
    return np.hstack([En, Con])


def fit_encoder(F, meas, bank, rank=8, lams=LAMS):
    """在已测基因上做内部留一选 λ，然后全量拟合。返回 (delta_hat[n_genes, No], best_lam, loo_corr)"""
    B = bank[meas]
    mean_o = B.mean(0)
    Vt = np.linalg.svd(B - mean_o, full_matrices=False)[2][:rank]
    Y = (B - mean_o) @ Vt.T
    Fm = np.hstack([F[meas], np.ones((len(meas), 1))])
    loo = {}
    for lam in lams:
        cs = []
        for i in range(len(meas)):
            m = np.arange(len(meas)) != i
            W = np.linalg.solve(Fm[m].T @ Fm[m] + lam * np.eye(Fm.shape[1]), Fm[m].T @ Y[m])
            d = (Fm[i] @ W) @ Vt + mean_o
            cs.append(pc(d, bank[meas[i]]))
        loo[lam] = float(np.mean(cs))
    best = max(lams, key=lambda L: loo[L])
    W = np.linalg.solve(Fm.T @ Fm + best * np.eye(Fm.shape[1]), Fm.T @ Y)
    dhat = (np.hstack([F, np.ones((F.shape[0], 1))]) @ W) @ Vt + mean_o
    return dhat.astype(np.float32), best, loo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary, allrows = {}, []
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}\n{"=" * 78}', flush=True)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train')
        pert = ds.pert_centroid('train')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        meas = np.where(valid)[0]
        F = build_features(ds, ds.split_mask('train'))
        dhat, best_lam, loo = fit_encoder(F, meas, bank)
        print(f'  λ 内部留一: ' + ', '.join(f'{L}:{v:.4f}' for L, v in loo.items()) +
              f' → 选中 λ={best_lam}')

        # ── CARE 检索（复用 pruned_model 的规则，保持口径一致）──
        from experiments.pruned_model import PrunedRetrievalModel
        retrieval = PrunedRetrievalModel(ds, EMB, k=15, calib=False)   # 先取未校准的 Δ̂ 矩阵
        d_ret = retrieval.delta_hat.copy()
        gmean = bank[meas].mean(0)

        # 幅度校准目标（与 CARE 同口径，train-only）：|O_pert − μ_ctrl|
        tgt = float(np.linalg.norm(pert - ctrl))

        def scale_to(dmat):
            unseen = [g for g in range(ds.n_genes) if g not in set(meas.tolist())]
            cur = float(np.mean([np.linalg.norm(dmat[g]) for g in unseen]))
            return dmat * (tgt / max(cur, 1e-12))

        d_gm = np.tile(gmean, (ds.n_genes, 1)).astype(np.float32)
        d_gm[meas] = bank[meas]
        d_lear = dhat.copy()
        d_lear[meas] = bank[meas]
        variants = {'gm': scale_to(d_gm), 'retrieval': scale_to(d_ret), 'learned': scale_to(d_lear)}
        for w in (0.3, 0.5, 0.7):
            variants[f'mix{w}'] = scale_to(w * d_lear + (1 - w) * d_ret)

        te = ds.split_mask('test')
        rows = []
        for c in np.unique(ds.conditions[te]):
            if c == 'ctrl':
                continue
            gs = [g for g in c.split('+') if g != 'ctrl']
            gi = [ds.gene2idx[g] for g in gs]
            cm = te & (ds.conditions == c)
            if int(cm.sum()) < 5:
                continue
            g_c = ds.adata.X[cm].mean(0)
            d_true = g_c - ctrl
            n_seen = sum(1 for x in gi if valid[x])
            kind = '1-gene' if len(gi) == 1 else '2-gene'
            de20 = np.argsort(np.abs(d_true))[-20:]
            for name, dm in variants.items():
                dh = dm[gi].sum(0)
                rows.append(dict(seed=seed, condition=c, kind=kind, n_seen=n_seen, method=name,
                                 corr_all=pc(dh, d_true),
                                 corr_all_allpert=pc(dh + (ctrl - pert), d_true + ctrl - pert),
                                 mse_20de=float(np.mean((dh[de20] - d_true[de20]) ** 2))))
        df = pd.DataFrame(rows)
        allrows.append(df)
        scen = [('0-seen', (df.kind == '2-gene') & (df.n_seen == 0)),
                ('1-seen', (df.kind == '2-gene') & (df.n_seen == 1)),
                ('2-seen', (df.kind == '2-gene') & (df.n_seen == 2)),
                ('1-gene', (df.kind == '1-gene'))]
        print(f'  {"场景":<8} {"方法":<10} {"n":>4} {"corr_all_allpert":>17} {"corr_all":>9} {"mse_20de":>9}')
        for lab, mask in scen:
            sub = df[mask]
            if not len(sub):
                continue
            for name in variants:
                s = sub[sub.method == name]
                print(f'  {lab:<8} {name:<10} {len(s):>4} {s.corr_all_allpert.mean():>17.4f} '
                      f'{s.corr_all.mean():>9.4f} {s.mse_20de.mean():>9.4f}')
            print('  ' + '-' * 62)
        for lab, mask in scen:
            sub = df[mask]
            for name in ('learned', 'mix0.5'):
                a = sub[sub.method == 'retrieval'].sort_values('condition').corr_all_allpert.values
                b = sub[sub.method == name].sort_values('condition').corr_all_allpert.values
                if len(a) == len(b) and len(a) > 3:
                    d = b - a
                    try:
                        from scipy.stats import wilcoxon
                        p = wilcoxon(d).pvalue
                    except Exception:
                        p = np.nan
                    print(f'  [{lab}] {name} vs retrieval: Δ={d.mean():+.4f} p={p:.3g}')
        summary[f'seed{seed}'] = dict(best_lam=best_lam, loo=loo)
        del ds
        gc.collect()

    pd.concat(allrows).to_csv(os.path.join(args.out, 'step0f_learned_encoder.csv'), index=False)
    with open(os.path.join(args.out, 'step0f_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n完成 → {args.out}/')


if __name__ == '__main__':
    main()

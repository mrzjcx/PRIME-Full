"""Step 0c：交互头的模块级端到端检验（train 拟合 → test 应用，无泄漏）。

背景（Step 0/0b 实测）：
  · 交互项 I = Δ12 − Δ1 − Δ2 幅度约为加性项的 45–50%，且 cos(I, add) ≈ −0.3~−0.4
  · 只用 4 个**响应派生标量**特征，在训练集内部严格 CV 上 R² = +0.04~+0.18（I≡0 时 ≈ 0）
  · 加性/检索（CARE）这类零参数基线**结构上不建模交互** → 该模块是"真的学到东西"的直接证据位

本脚本回答一个具体问题：**把这个交互头接到加性基线上，指标会不会变好？**
  Δ̂ = δ1 + δ2 + α · Î ,  α ∈ {0, 0.25, ..., 1.5}
  对照：additive(α=0) / retrieval(CARE) / 真值交互上界(α=1 但 Î 用真值 → oracle 上界)

全部只用训练集拟合（交互头、低秩基、特征统计）；测试集真值仅用于评估。
用法: python3 -u analysis/step0c_interaction_head.py --seeds 0 1 2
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
from experiments.pruned_model import PrunedRetrievalModel  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def features(d1, d2):
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    add = d1 + d2
    return np.array([np.dot(d1, d2) / max(n1 * n2, 1e-12), np.linalg.norm(add), n1, n2], np.float64)


def collect(ds, mask, ctrl, valid, bank, need_both=True):
    out = []
    for c in np.unique(ds.conditions[mask]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2:
            continue
        gi = [ds.gene2idx[g] for g in gs]
        if need_both and not all(valid[x] for x in gi):
            continue
        cm = mask & (ds.conditions == c)
        if int(cm.sum()) < 5:
            continue
        out.append(dict(cond=c, i=gi[0], j=gi[1],
                        d12=ds.adata.X[cm].mean(axis=0) - ctrl,
                        n_cells=int(cm.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--rank', type=int, default=10, help='交互输出的低秩基维数')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows, summary = [], {}
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}\n{"=" * 78}', flush=True)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train')
        pert = ds.pert_centroid('train')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        retrieval = PrunedRetrievalModel(ds, EMB, k=15, calib=True)

        tr = collect(ds, ds.split_mask('train'), ctrl, valid, bank, need_both=True)
        te = collect(ds, ds.split_mask('test'), ctrl, valid, bank, need_both=False)

        # ── 交互头：只用训练组合拟合（特征与目标都来自训练集）──
        Ftr = np.hstack([np.stack([features(bank[x['i']], bank[x['j']]) for x in tr]),
                         np.ones((len(tr), 1))])
        A = np.stack([x['d12'] for x in tr])
        A = A - A.mean(0, keepdims=True)
        Vt = np.linalg.svd(A, full_matrices=False)[2][:args.rank]
        Ytr = np.stack([x['d12'] - bank[x['i']] - bank[x['j']] for x in tr]) @ Vt.T
        W = np.linalg.solve(Ftr.T @ Ftr + 1.0 * np.eye(Ftr.shape[1]), Ftr.T @ Ytr)
        print(f'  交互头: 训练组合 n={len(tr)}，秩 r={args.rank}，'
              f'参数 {Ftr.shape[1]}×{args.rank} = {Ftr.shape[1] * args.rank}')

        alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
        rows = []
        for x in te:
            d_true_c = x['d12']
            i, j = x['i'], x['j']
            d1 = bank[i] if valid[i] else None
            d2 = bank[j] if valid[j] else None
            n_seen = int(valid[i]) + int(valid[j])
            # 未见的一侧用检索/全局均值兜底（与 additive 基线同口径）
            if d1 is None or d2 is None:
                fill = bank[np.where(valid)[0]].mean(0)
                d1 = d1 if d1 is not None else fill
                d2 = d2 if d2 is not None else fill
            add = d1 + d2
            f = np.hstack([features(d1, d2), [1.0]])
            I_hat = (f @ W) @ Vt
            I_true = d_true_c - add
            for a in alphas:
                dh = add + a * I_hat
                rows.append(dict(seed=seed, condition=x['cond'], n_seen=n_seen, alpha=a,
                                 corr_all_allpert=pc(dh + (ctrl - pert), d_true_c + ctrl - pert),
                                 corr_all=pc(dh, d_true_c),
                                 mse_20de=float(np.mean((dh[np.argsort(np.abs(d_true_c))[-20:]] -
                                                         d_true_c[np.argsort(np.abs(d_true_c))[-20:]]) ** 2))))
            # 对照：CARE 检索通路 / 真值交互 oracle
            dh_ret = retrieval.predict_condition([i, j]) - ctrl
            rows.append(dict(seed=seed, condition=x['cond'], n_seen=n_seen, alpha=np.nan,
                             corr_all_allpert=pc(dh_ret + (ctrl - pert), d_true_c + ctrl - pert),
                             corr_all=pc(dh_ret, d_true_c),
                             mse_20de=float(np.mean((dh_ret[np.argsort(np.abs(d_true_c))[-20:]] -
                                                     d_true_c[np.argsort(np.abs(d_true_c))[-20:]]) ** 2))))
            dh_or = add + I_true
            rows.append(dict(seed=seed, condition=x['cond'], n_seen=n_seen, alpha=99,
                             corr_all_allpert=pc(dh_or + (ctrl - pert), d_true_c + ctrl - pert),
                             corr_all=pc(dh_or, d_true_c),
                             mse_20de=float(np.mean((dh_or[np.argsort(np.abs(d_true_c))[-20:]] -
                                                     d_true_c[np.argsort(np.abs(d_true_c))[-20:]]) ** 2))))
        df = pd.DataFrame(rows)
        all_rows.append(df)
        print(f'  {"α":>6} {"n":>4} {"corr_all_allpert":>17} {"corr_all":>9} {"mse_20de":>9}')
        sub = df[df.n_seen == 2]
        print(f'  --- 2-seen（两侧单基因均已测，n={sub.condition.nunique()}）---')
        for a in alphas:
            s = sub[sub.alpha == a]
            if len(s):
                print(f'  {a:>6.2f} {len(s):>4} {s.corr_all_allpert.mean():>17.4f} '
                      f'{s.corr_all.mean():>9.4f} {s.mse_20de.mean():>9.4f}')
        s = sub[sub.alpha.isna()]
        print(f'  {"CARE":>6} {len(s):>4} {s.corr_all_allpert.mean():>17.4f} '
              f'{s.corr_all.mean():>9.4f} {s.mse_20de.mean():>9.4f}')
        s = sub[sub.alpha == 99]
        print(f'  {"oracle":>6} {len(s):>4} {s.corr_all_allpert.mean():>17.4f} '
              f'{s.corr_all.mean():>9.4f} {s.mse_20de.mean():>9.4f}')
        # 1-seen（一侧未见，用均值兜底）
        sub1 = df[(df.n_seen == 1) & (df.alpha.isin([0.0, 0.5, 1.0, 99]))]
        if len(sub1):
            print(f'  --- 1-seen（n={sub1.condition.nunique()}）---')
            for a in (0.0, 0.5, 1.0, 99):
                s = sub1[sub1.alpha == a]
                if len(s):
                    print(f'  {a:>6.2f} {len(s):>4} {s.corr_all_allpert.mean():>17.4f} '
                          f'{s.corr_all.mean():>9.4f} {s.mse_20de.mean():>9.4f}')
        b = sub[sub.alpha == 0.0].corr_all_allpert.mean()
        best = max(alphas, key=lambda a: sub[sub.alpha == a].corr_all_allpert.mean())
        summary[f'seed{seed}'] = dict(
            n_2seen=int(sub.condition.nunique()),
            additive=float(b),
            best_alpha=float(best),
            best=float(sub[sub.alpha == best].corr_all_allpert.mean()),
            care=float(sub[sub.alpha.isna()].corr_all_allpert.mean()),
            oracle=float(sub[sub.alpha == 99].corr_all_allpert.mean()))
        del ds
        gc.collect()

    pd.concat(all_rows).to_csv(os.path.join(args.out, 'step0c_interaction_head.csv'), index=False)
    print(f'\n===== 汇总（2-seen, corr_all_allpert）=====')
    for k, v in summary.items():
        print(f'  {k}: additive={v["additive"]:.4f}  best(α={v["best_alpha"]})={v["best"]:.4f}  '
              f'CARE={v["care"]:.4f}  oracle={v["oracle"]:.4f}')
    with open(os.path.join(args.out, 'step0c_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'完成 → {args.out}/')


if __name__ == '__main__':
    main()

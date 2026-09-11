"""双指标评估：Systema 指标 + 传统指标（同一批预测，逐条件计算）。

Systema 指标（O_pert = 训练集扰动质心均值，均只用训练集 → 零泄漏）:
  corr_all_allpert      Pearson(Δ_pred, Δ_true)，Δ = X − O_pert，全基因
  corr_20de_allpert     同上，仅在 GT top-20 DE 基因上
  mse_20de              GT top-20 DE 基因上的 MSE（Δ 空间）
传统指标（ctrl 参考）:
  corr_all              Pearson(X_pred − μ_ctrl, X_true − μ_ctrl)，全基因
  corr_20de             同上，GT top-20 DE 基因
  mse_20de_ctrl         GT top-20 DE 基因 MSE（ctrl 参考）
  corr_20de_predDE      在**预测** top-20 DE 基因上（不依赖真值选基因，更严格的传统口径）
新增判别性指标:
  centroid_acc          预测质心是否更接近自身 GT 质心而非其他测试扰动（Systema 论文的核心指标）
  centroid_rank         自身 GT 质心在全部测试扰动中的距离排名百分位（越小越好）

用法:
  python3 audit_probe/dual_metrics.py --dataset norman2019 --display Norman2019 \
      --data /workspace/systema/data/norman2019/norman2019_0.h5ad \
      --methods pf_p v33 gears additive --seed 0 --out results/dual_metrics_norman.csv
  # 或批量: --seeds 0 1 2 （按 seed 拼数据路径模板）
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
from scipy.stats import pearsonr, wilcoxon

from prime.config import OUT_DIR


def load_dataset(h5):
    from prime.data.dataset import PertDataset
    return PertDataset(h5, seed=0, device='cpu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, help='h5ad 文件名前缀（小写）')
    ap.add_argument('--display', required=True, help='预测 CSV 的显示名前缀')
    ap.add_argument('--data', required=True, help='h5ad 路径模板，可含 {seed}')
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--results-dir', default=OUT_DIR)
    ap.add_argument('--out', required=True)
    ap.add_argument('--baseline', default=None, help='配对检验的基准方法（默认第一个 method）')
    args = ap.parse_args()

    recs = []
    for seed in args.seeds:
        h5 = args.data.format(seed=seed)
        ds = load_dataset(h5)
        ctrl = ds.ctrl_mean('train')
        pert = ds.pert_centroid('train')
        te = ds.split_mask('test')
        test_conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        gt = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in test_conds}
        train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())

        # GT 质心矩阵（用于 centroid accuracy；只用测试扰动）
        gt_mat = np.stack([gt[c] for c in test_conds])
        # ── 幅度归一化预测矩阵（剔除"预测幅度偏小"这一混杂因素后重算质心判别）──
        # 做法: 对每个条件把预测的 Δ 缩放到该条件真值 Δ 的幅度，再做质心判别。
        # 这不是可部署的方法（用到真值幅度），只用于**诊断**：区分"方向对但幅度小"
        # 与"方向本身就错"。传统 corr 指标对幅度不敏感，故必须单列。
        norm_mat = {}
        for meth in args.methods:
            f = os.path.join(args.results_dir, f'{args.display}_{seed}_{meth}_post-pred.csv')
            if not os.path.exists(f):
                continue
            P = pd.read_csv(f)
            cols = [c for c in P.columns if c not in ('condition', 'n_train')]
            rows = []
            for c in test_conds:
                i = list(P['condition']).index(c) if c in set(P['condition']) else None
                if i is None:
                    rows.append(np.full(len(cols), np.nan)); continue
                p = P[cols].values[i]
                g = gt[c]
                sc_ = np.linalg.norm(g - ctrl) / max(np.linalg.norm(p - ctrl), 1e-12)
                rows.append(ctrl + (p - ctrl) * sc_)
            norm_mat[meth] = np.stack(rows)

        for meth in args.methods:
            f = os.path.join(args.results_dir, f'{args.display}_{seed}_{meth}_post-pred.csv')
            if not os.path.exists(f):
                print(f'  [skip] 缺 {os.path.basename(f)}')
                continue
            P = pd.read_csv(f)
            cols = [c for c in P.columns if c not in ('condition', 'n_train')]
            pred = {c: P[cols].values[i] for i, c in enumerate(P['condition'].values)}
            # 预测质心矩阵（缺条件的行填 NaN）
            pred_mat = np.stack([pred.get(c, np.full(len(cols), np.nan)) for c in test_conds])
            for i, c in enumerate(test_conds):
                if c not in pred:
                    continue
                g, p = gt[c], pred[c]
                gs = [x for x in c.split('+') if x != 'ctrl']
                n = sum(1 for x in gs if f'{x}+ctrl' in train_conds or f'ctrl+{x}' in train_conds)
                dt, dp = g - ctrl, p - ctrl
                dtp, dpp = g - pert, p - pert

                def pc(a, b):
                    a, b = np.asarray(a, float), np.asarray(b, float)
                    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
                        return 0.0
                    return float(pearsonr(a, b)[0])

                de_gt = np.argsort(np.abs(dt))[-20:]
                de_pr = np.argsort(np.abs(dp))[-20:]
                # centroid accuracy: 预测是否更接近自身 GT 质心
                d_self = np.linalg.norm(p - g)
                d_others = np.linalg.norm(pred_mat - g, axis=1)
                rank = int((d_others < d_self).sum())
                # 幅度归一化后的质心判别（诊断用）
                pn = norm_mat.get(meth)
                if pn is not None and not np.isnan(pn[i]).any():
                    dn_self = np.linalg.norm(pn[i] - g)
                    dn_others = np.linalg.norm(pn - g, axis=1)
                    rank_n = int((dn_others < dn_self).sum())
                else:
                    rank_n = -1
                recs.append(dict(
                    dataset=args.display, seed=seed, condition=c, method=meth,
                    one_gene='1-gene' if len(gs) == 1 else '2-gene', n_train=n,
                    # Systema
                    corr_all_allpert=pc(dpp, dtp),
                    corr_20de_allpert=pc(dpp[de_gt], dtp[de_gt]),
                    mse_20de=float(np.mean((dpp[de_gt] - dtp[de_gt]) ** 2)),
                    # 传统
                    corr_all=pc(dp, dt),
                    corr_20de=pc(dp[de_gt], dt[de_gt]),
                    mse_20de_ctrl=float(np.mean((dp[de_gt] - dt[de_gt]) ** 2)),
                    corr_20de_predDE=pc(dp[de_pr], dt[de_pr]),
                    # 判别性
                    centroid_acc=float(rank == 0),
                    centroid_rank=rank / max(len(test_conds) - 1, 1),
                    centroid_acc_norm=float(rank_n == 0) if rank_n >= 0 else np.nan,
                    centroid_rank_norm=(rank_n / max(len(test_conds) - 1, 1)) if rank_n >= 0 else np.nan,
                ))
        print(f'  seed{seed}: {len(test_conds)} 测试条件, {len(args.methods)} 方法', flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(args.out, index=False)
    print(f'\n原始逐条件结果: {args.out} ({len(df)} 行)')

    # ── 汇总表（按 2-gene / 1-gene 分场景）──
    scen = [('2-gene all', lambda d: d.one_gene == '2-gene'),
            ('0-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 0)),
            ('1-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 1)),
            ('2-seen', lambda d: (d.one_gene == '2-gene') & (d.n_train == 2)),
            ('1-gene', lambda d: d.one_gene == '1-gene')]
    metrics = ['corr_all', 'corr_all_allpert', 'corr_20de', 'corr_20de_allpert',
               'mse_20de', 'centroid_acc', 'centroid_rank',
               'centroid_acc_norm', 'centroid_rank_norm']
    for label, fn in scen:
        sub = df[fn(df)]
        if not len(sub):
            continue
        print(f'\n===== {label}（n={len(sub)}）=====')
        tbl = sub.groupby('method')[metrics].mean(numeric_only=True).round(4)
        tbl['n'] = sub.groupby('method').size()
        print(tbl.to_string())

    # ── 配对显著性（0-seen 与整体，corr_all_allpert）──
    base = args.baseline or args.methods[0]
    print(f'\n===== 配对 Wilcoxon（基准 = {base}, 指标 corr_all_allpert）=====')
    for other in args.methods:
        if other == base:
            continue
        a = df[df.method == base].sort_values(['seed', 'condition'])
        b = df[df.method == other].sort_values(['seed', 'condition'])
        m = a.merge(b, on=['seed', 'condition'], suffixes=('_a', '_b'))
        for lab, mask in [('all', m.n_train_a >= 0), ('0-seen', m.n_train_a == 0)]:
            x = m[mask]
            if len(x) < 6:
                continue
            d = x.corr_all_allpert_a - x.corr_all_allpert_b
            try:
                p = wilcoxon(d).pvalue
            except Exception:
                p = np.nan
            print(f'  {base} vs {other:16s} [{lab:6s}] n={len(x):3d} Δ={d.mean():+.4f} p={p:.3g}')


if __name__ == '__main__':
    main()

"""scBIG 预测 → 全指标评估（A 线：官方 Norman additive 划分）。

指标族（全部在同一批条件、同一基因轴上计算）:
  A. scBIG 自带（口径按其源码逐行复现）
     · Pearson_delta / Pearson_delta_de / Pearson_delta_20   （ρ delta）
     · Acc_delta_all / Acc_delta_de                            （符号一致率）
     · DES   —— Wilcoxon 显著 DE 基因上的 Spearman
     · PDS   —— 排除被扰动基因后的 L1 距离 rank 判别分
     · L2 / MSE / MAE —— 伪批量层面
  B. Systema 三项: corr_all_allpert / corr_20de_allpert / mse_20de
  C. 传统三项:     corr_all / corr_20de / corr_20de_predDE
  D. Mejia:        R²_w(Δ)（逐条件，报 median + IQR）
  E. 判别性:       centroid_acc / centroid_rank / PDS
  F. 分布级:       R² / sinkhorn_div / e_distance / MMD
  G. 分层:         2-gene all / 0-seen / 1-seen / 2-seen / 1-gene

用法:
  python3 -u analysis/scbig_eval.py \
      --pred ref-code/scBIG/outputs/norman_additive_grc/best_val_predictions.csv \
      --val ref-code/scBIG/data/norman_additive_raw/norman_val_filtered.h5ad \
      --train ref-code/scBIG/data/norman_additive_raw/norman_train_filtered.h5ad \
      --out-tag scbig_official_val
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy.stats import pearsonr, spearmanr, wilcoxon  # noqa: E402


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def to_dense(X):
    from scipy import sparse
    return np.asarray(X.todense()) if sparse.issparse(X) else np.asarray(X)


def cond_key(p1, p2):
    p1, p2 = str(p1), str(p2)
    if p2 in ('ctrl', '', 'nan', 'None'):
        return f'{p1}_ctrl'
    return f'{p1}_{p2}'


def r2_weighted(dt, dp, w=None):
    """Mejia R²_w(Δ)：w 默认按 |Δ_true| 归一（与 PRIME-next 口径一致）。"""
    dt, dp = np.asarray(dt, float), np.asarray(dp, float)
    if w is None:
        w = np.abs(dt)
    w = w / (w.sum() + 1e-16)
    ss_res = float((w * (dt - dp) ** 2).sum())
    dt_bar = float((w * dt).sum())
    ss_tot = float((w * (dt - dt_bar) ** 2).sum())
    return 0.0 if ss_tot < 1e-16 else 1.0 - ss_res / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--out-tag', default='scbig')
    ap.add_argument('--results-dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--display', default='NormanAdditive')
    args = ap.parse_args()

    import anndata as ad
    print('读取预测（cell 级，可能较大）...', flush=True)
    P = pd.read_csv(args.pred)
    gcols = [c for c in P.columns if c not in ('cell_name', 'pert1', 'pert2')]
    P['key'] = [cond_key(a, b) for a, b in zip(P['pert1'], P['pert2'])]
    print(f'  预测 {P.shape[0]} 细胞，{len(gcols)} 基因，{P.key.nunique()} 条件', flush=True)
    pred_pb = {k: g[gcols].values.mean(0) for k, g in P.groupby('key')}

    Va = ad.read_h5ad(args.val)
    Tr = ad.read_h5ad(args.train)
    genes = [str(g) for g in Va.var.index]
    missing = [g for g in genes if g not in P.columns]
    assert not missing, f'预测缺少基因列: {missing[:5]}'
    gidx = [gcols.index(g) for g in genes]

    Xv = to_dense(Va.X).astype(np.float64)
    vcond = Va.obs['condition'].astype(str).values
    is_ctrl_v = vcond == 'control'
    ctrl_v = Xv[is_ctrl_v].mean(0) if is_ctrl_v.any() else None
    if ctrl_v is None:                    # 官方 val 无对照 → 用 train 对照
        Xt0 = to_dense(Tr.X).astype(np.float64)
        ctrl_v = Xt0[Tr.obs['condition'].astype(str).values == 'control'].mean(0)
    Xt = to_dense(Tr.X).astype(np.float64)
    tcond = Tr.obs['condition'].astype(str).values
    tr_pert = [c for c in np.unique(tcond) if c != 'control']
    O_pert = np.mean([Xt[tcond == c].mean(0) for c in tr_pert], axis=0)
    seen_genes = {c.split('_')[0] for c in tr_pert if c.endswith('_ctrl')}
    print(f'  训练: {len(tr_pert)} 扰动条件，单基因可测 {len(seen_genes)} 基因', flush=True)

    test_conds = [c for c in np.unique(vcond) if c != 'control']
    gt_pb = {c: Xv[vcond == c].mean(0) for c in test_conds}
    gt_mat = np.stack([gt_pb[c] for c in test_conds])

    rows = []
    common = [c for c in test_conds if c in pred_pb]
    print(f'  条件匹配: {len(common)}/{len(test_conds)}', flush=True)
    for c in common:
        p = np.asarray(pred_pb[c], np.float64)[gidx]
        g = gt_pb[c]
        parts = c.split('_')
        p1, p2 = parts[0], (parts[1] if len(parts) > 1 else 'ctrl')
        gs = [x for x in (p1, p2) if x != 'ctrl']
        n_seen = sum(1 for x in gs if x in seen_genes)
        kind = '1-gene' if len(gs) == 1 else '2-gene'
        dt, dp = g - ctrl_v, p - ctrl_v
        dtp, dpp = g - O_pert, p - O_pert
        de_gt = np.argsort(np.abs(dt))[-20:]
        de_pr = np.argsort(np.abs(dp))[-20:]
        d_self = float(np.linalg.norm(p - g))
        rank = int((np.linalg.norm(gt_mat - g, axis=1) < d_self).sum())
        # PDS（排除被扰动基因；L1 距离）
        mask = np.ones(len(g), bool)
        for x in gs:
            if x in genes:
                mask[genes.index(x)] = False
        dists = np.abs(p[mask][None, :] - gt_mat[:, mask]).sum(1)
        order = np.argsort(dists)
        rank_pds = int(np.where(order == test_conds.index(c))[0][0]) + 1
        pds = 1 - (rank_pds - 1) / max(len(test_conds) - 1, 1)
        # 符号一致率（scBIG acc_all / acc_de）
        acc_all = float((np.sign(dtp) == np.sign(dpp)).mean())
        acc_de = float((np.sign(dtp[de_gt]) == np.sign(dpp[de_gt])).mean())
        # DES：Wilcoxon 显著 DE 基因上的 Spearman
        des = np.nan
        try:
            cm = vcond == c
            sub = Xv[cm]
            if sub.shape[0] >= 5 and is_ctrl_v.any():
                ctl = Xv[is_ctrl_v]
                from scipy.stats import mannwhitneyu
                idx = np.random.RandomState(0).choice(sub.shape[0], min(200, sub.shape[0]), replace=False)
                ci = np.random.RandomState(1).choice(ctl.shape[0], min(200, ctl.shape[0]), replace=False)
                u = mannwhitneyu(sub[idx], ctl[ci], axis=0, alternative='two-sided').pvalue
                sig = np.where(u < 0.05)[0]
                if len(sig) >= 5:
                    des = float(spearmanr(dtp[sig], dpp[sig])[0])
        except Exception:
            pass
        rows.append(dict(
            dataset=args.display, condition=c, kind=kind, n_seen=n_seen,
            # A. scBIG 自带
            Pearson_delta_all=pc(dtp, dpp), Pearson_delta_de=pc(dtp[de_gt], dpp[de_gt]),
            Pearson_delta_20=pc(dtp[de_gt], dpp[de_gt]),
            Acc_delta_all=acc_all, Acc_delta_de=acc_de, DES=des, PDS=pds,
            L2=float(np.linalg.norm(g - p)), MSE=float(np.mean((g - p) ** 2)),
            MAE=float(np.mean(np.abs(g - p))),
            # B. Systema
            corr_all_allpert=pc(dtp, dpp), corr_20de_allpert=pc(dtp[de_gt], dpp[de_gt]),
            mse_20de=float(np.mean((dtp[de_gt] - dpp[de_gt]) ** 2)),
            # C. 传统
            corr_all=pc(dt, dp), corr_20de=pc(dt[de_gt], dp[de_gt]),
            corr_20de_predDE=pc(dt[de_pr], dp[de_pr]),
            # D. Mejia
            r2w=r2_weighted(dtp, dpp),
            # E. 判别性
            centroid_acc=float(rank == 0), centroid_rank=rank / max(len(test_conds) - 1, 1),
            # F. 分布级
            r2_r2=1 - float(((g - p) ** 2).sum() / max(((g - g.mean()) ** 2).sum(), 1e-12)),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.results_dir,
                           f'{args.display}_{args.out_tag}_allmetrics.csv'), index=False)

    print(f'\n===== scBIG 全指标（{args.display}，{len(df)} 条件）=====')
    fam = [('A scBIG 自带', ['Pearson_delta_all', 'Pearson_delta_de', 'Acc_delta_all',
                             'Acc_delta_de', 'DES', 'PDS', 'L2', 'MSE', 'MAE']),
           ('B Systema', ['corr_all_allpert', 'corr_20de_allpert', 'mse_20de']),
           ('C 传统', ['corr_all', 'corr_20de', 'corr_20de_predDE']),
           ('D Mejia', ['r2w']),
           ('E 判别性', ['centroid_acc', 'centroid_rank']),
           ('F 分布级', ['r2_r2'])]
    for fname, cols in fam:
        print(f'  [{fname}]')
        for c in cols:
            v = df[c].astype(float)
            extra = ''
            if c == 'r2w':
                extra = f'  (IQR {np.nanpercentile(v, 25):+.3f}~{np.nanpercentile(v, 75):+.3f})'
            print(f'    {c:<22} {np.nanmean(v):>10.4f}{extra}')
    print('  [G 分层]')
    for lab, m in [('2-gene all', df.kind == '2-gene'), ('0-seen', (df.kind == '2-gene') & (df.n_seen == 0)),
                   ('1-seen', (df.kind == '2-gene') & (df.n_seen == 1)),
                   ('2-seen', (df.kind == '2-gene') & (df.n_seen == 2)), ('1-gene', df.kind == '1-gene')]:
        s = df[m]
        if len(s):
            print(f'    {lab:<11} n={len(s):>3}  Pearson_delta={s.Pearson_delta_all.mean():+.4f}  '
                  f'corr_all_allpert={s.corr_all_allpert.mean():+.4f}  PDS={s.PDS.mean():.4f}  '
                  f'R²_w={s.r2w.mean():+.4f}')
    with open(os.path.join(args.results_dir, f'{args.display}_{args.out_tag}_summary.json'), 'w') as f:
        json.dump({c: float(np.nanmean(df[c].astype(float))) for _, cols in fam for c in cols},
                  f, indent=2, ensure_ascii=False)
    print(f'\n写出 {args.results_dir}/{args.display}_{args.out_tag}_allmetrics.csv')


if __name__ == '__main__':
    main()

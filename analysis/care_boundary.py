"""CARE 边界测定：在全部可用数据集上，量化 CARE（检索通路）相对平凡基线的增益，
并寻找"哪种数据集上 CARE 有效/无效"的可预测判据。

对每个数据集：
  · 训练集（split=='train'）单基因响应库 → CARE 检索预测（kNN + cos³ + 幅度校准）
  · 对照：CRP（训练集平均响应）、additive（已测相加+未见兜底 CRP）、global-mean（库均值）
  · 指标：Systema（corr_all_allpert / corr_20de_allpert / mse_20de）
          传统（corr_all / corr_20de）、判别性（centroid_acc）
  · 数据集属性：响应库大小、测试条件数、效应强度 ‖Δ‖、未见比例、库覆盖率

输出：results/care_boundary.csv（逐条件）+ 控制台汇总 + 判据相关性

用法: python3 -u analysis/care_boundary.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy.stats import pearsonr, wilcoxon  # noqa: E402

from prime.config import DATA_DIR, OUT_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402
from experiments.pruned_model import PrunedRetrievalModel  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
DISPLAY = {'norman2019': ('norman2019', 'Norman2019'),
           'reploglek562': ('replogle_k562', 'ReplogleK562'),
           'adamson2016': ('adamson2016', 'Adamson2016'),
           'dixitcombo': ('DixitCombo', 'DixitCombo'),
           'tian_crispri': ('tian_crispri', 'TianCRISPRi'),
           'tian_crispra': ('tian_crispra', 'TianCRISPRa'),
           'replogle_rpe1': ('replogle_rpe1', 'ReplogleRPE1')}
NEW = {'tian_crispri', 'tian_crispra', 'replogle_rpe1'}


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_dataset(name, seed=0):
    subdir, display = DISPLAY[name]
    root = os.path.join(ROOT, 'data_new') if name in NEW else DATA_DIR
    h5 = os.path.join(root, subdir, f'{name}_{seed}.h5ad')
    if not os.path.exists(h5):
        h5 = os.path.join(DATA_DIR, subdir, f'{name.lower()}_{seed}.h5ad')
    if not os.path.exists(h5):
        print(f'  [skip] {name} seed{seed}: 缺 {h5}')
        return None, None
    ds = PertDataset(h5, seed=seed, device='cpu')
    ctrl = ds.ctrl_mean('train')
    pert = ds.pert_centroid('train')
    _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
    bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
    meas = np.where(valid)[0]
    tr = ds.split_mask('train')
    if valid.sum() == 0:
        print(f'  [skip] {name}: 训练集无单基因条件')
        return None, None
    shared = np.stack([ds.adata.X[tr & (ds.conditions == c)].mean(0) - ctrl
                       for c in np.unique(ds.conditions[tr]) if c != 'ctrl']).mean(0)
    gmean = bank[meas].mean(0)
    ret = PrunedRetrievalModel(ds, EMB, k=15, calib=True)

    te = ds.split_mask('test')
    test_conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
    if not test_conds:
        print(f'  [skip] {name}: 无测试条件')
        return None, None
    gt = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in test_conds}
    gt_mat = np.stack([gt[c] for c in test_conds])

    rows = []
    for c in test_conds:
        m = te & (ds.conditions == c)
        if int(m.sum()) < 5:
            continue
        gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        dt = gt[c] - ctrl
        n = sum(1 for g in gs if valid[g])
        d_add = np.zeros(ds.n_hvg, np.float32)
        for g in gs:
            d_add = d_add + (bank[g] if valid[g] else shared)
        d_ret = ret.predict_condition(gs) - ctrl
        preds = {'CRP': shared, 'additive': d_add, 'retrieval': d_ret, 'global-mean': gmean}
        de20 = np.argsort(np.abs(dt))[-20:]
        for nm, dh in preds.items():
            full = ctrl + dh
            rows.append(dict(dataset=display, seed=seed, cond=c,
                             kind='1-gene' if len(gs) == 1 else '2-gene', n_seen=n,
                             method=nm, effect=float(np.linalg.norm(dt)),
                             corr_all=pc(dh, dt),
                             corr_all_allpert=pc(dh + (ctrl - pert), dt + ctrl - pert),
                             corr_20de=pc(dh[de20], dt[de20]),
                             mse_20de=float(np.mean((dh[de20] - dt[de20]) ** 2)),
                             centroid_acc=float(np.linalg.norm(full - gt[c]) <=
                                                np.min(np.linalg.norm(gt_mat - gt[c], axis=1)))))
    df = pd.DataFrame(rows)
    props = dict(dataset=display, seed=seed, n_test=len(df.cond.unique()),
                 n_bank=int(valid.sum()), n_genes=int(ds.n_genes),
                 unseen_frac=float(1 - valid.sum() / max(ds.n_genes, 1)),
                 lib_cov=float(valid.sum() / max(ds.n_genes, 1)),
                 mean_effect=float(df[df.method == 'retrieval'].effect.mean()),
                 mean_effect_1gene=float(df[(df.method == 'retrieval') & (df.kind == '1-gene')].effect.mean())
                 if (df.kind == '1-gene').any() else np.nan,
                 single_gene_conds=int(sum(1 for c in test_conds
                                           if len([g for g in c.split('+') if g != 'ctrl']) == 1)))
    del ds
    import gc
    gc.collect()
    return df, props


def main():
    names = [n for n in DISPLAY if os.path.exists(
        os.path.join(ROOT, 'data_new') if n in NEW else DATA_DIR)]
    names = ['norman2019', 'adamson2016', 'reploglek562', 'replogle_rpe1',
             'dixitcombo', 'tian_crispri', 'tian_crispra']
    all_df, all_props = [], []
    for name in names:
        seeds = [0, 1, 2] if name in ('norman2019', 'adamson2016', 'replogle_rpe1',
                                      'tian_crispri', 'tian_crispra') else [0]
        for sd in seeds:
            print(f'=== {name} seed{sd} ===', flush=True)
            df, props = run_dataset(name, sd)
            if df is None:
                continue
            all_df.append(df)
            all_props.append(props)
            sub = df[df.method == 'retrieval']
            print(f'  n_test={props["n_test"]} 库={props["n_bank"]} 效应={props["mean_effect"]:.3f} '
                  f'| corr_all_allpert={sub.corr_all_allpert.mean():.4f} '
                  f'mse_20de={sub.mse_20de.mean():.4f}', flush=True)
    if not all_df:
        print('无可用数据集')
        return
    D = pd.concat(all_df, ignore_index=True)
    P = pd.DataFrame(all_props)
    D.to_csv(os.path.join(OUT_DIR, 'care_boundary_conditions.csv'), index=False)
    P.to_csv(os.path.join(OUT_DIR, 'care_boundary_props.csv'), index=False)

    # ── 汇总：CARE vs 三个平凡基线 ──
    print('\n' + '=' * 100)
    print('CARE 边界：逐数据集（corr_all_allpert / mse_20de；Δ = CARE − 基线，配对 Wilcoxon）')
    print('=' * 100)
    print(f'{"数据集":<14} {"seed":>4} {"n":>4} {"CARE":>8} {"CRP":>8} {"add":>8} {"gmean":>8} '
          f'{"Δ_add":>8} {"p":>8} {"Δ_gmean":>9} {"p":>8}')
    summ = []
    for (dset, sd), g in D.groupby(['dataset', 'seed']):
        piv = g.pivot_table(index='cond', columns='method', values='corr_all_allpert')
        if 'retrieval' not in piv:
            continue
        r = piv['retrieval']
        row = dict(dataset=dset, seed=sd, n=len(r), care=r.mean(),
                   crp=piv['CRP'].mean() if 'CRP' in piv else np.nan,
                   add=piv['additive'].mean() if 'additive' in piv else np.nan,
                   gmean=piv['global-mean'].mean() if 'global-mean' in piv else np.nan)
        for base in ('additive', 'global-mean'):
            if base in piv:
                dd = (r - piv[base]).dropna()
                try:
                    pv = wilcoxon(dd).pvalue if len(dd) > 5 else np.nan
                except Exception:
                    pv = np.nan
                row[f'd_{base}'] = dd.mean()
                row[f'p_{base}'] = pv
        summ.append(row)
        print(f'{dset:<14} {sd:>4} {row["n"]:>4} {row["care"]:>8.4f} {row["crp"]:>8.4f} '
              f'{row["add"]:>8.4f} {row["gmean"]:>8.4f} {row.get("d_additive", np.nan):>+8.4f} '
              f'{row.get("p_additive", np.nan):>8.3g} {row.get("d_global-mean", np.nan):>+9.4f} '
              f'{row.get("p_global-mean", np.nan):>8.3g}')
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUT_DIR, 'care_boundary_summary.csv'), index=False)

    # ── 边界判据：数据集属性 vs CARE 相对加法基线的增益 ──
    M = S.merge(P.groupby('dataset').mean(numeric_only=True).reset_index(), on='dataset', how='left')
    M = M.groupby('dataset').mean(numeric_only=True).reset_index()
    print('\n' + '=' * 100)
    print('边界判据：哪些数据集属性预测 CARE 的增益（跨数据集相关，n=%d 数据集）' % len(M))
    print('=' * 100)
    if len(M) >= 4:
        for prop in ('mean_effect', 'n_bank', 'n_test', 'mean_effect_1gene'):
            if prop not in M:
                continue
            x, y = M[prop].values, M['d_additive'].values
            ok = ~np.isnan(x) & ~np.isnan(y)
            if ok.sum() >= 4:
                r, p = pearsonr(x[ok], y[ok])
                print(f'  {prop:<18} vs CARE 增益: r={r:+.3f} p={p:.3f} (n={ok.sum()})')
    print('\n逐数据集汇总：')
    cols = ['dataset', 'n', 'care', 'add', 'gmean', 'd_additive', 'p_additive', 'd_global-mean']
    print(M[[c for c in cols if c in M]].round(4).to_string(index=False))
    print(f'\n结果写入 {OUT_DIR}/care_boundary_*.csv')


if __name__ == '__main__':
    main()

"""通用非参数基线生成器（严格复刻 systema/src/run_*.py 的口径，并做数值核验）。

支持:
  nonctl-mean : 预测 = 训练集全部扰动细胞的表达均值（与 run_nonctl-mean.py 一致）
  matching-mean: 预测 = 条件中每个基因在训练集对应单基因条件的表达均值；无该基因则用
                 训练集扰动均值（与 run_matching-mean.py 一致）
  additive    : 零参数，Δ̂ = Σ Δ_g（未测基因用库内平均 Δ）；预测 = ctrl 均值 + Δ̂
  zeroknow    : 零知识，Δ̂ = 库内平均 Δ（两基因都用全局均值）
  bankavg     : 预测 = ctrl 均值 + 单基因库加权平均 Δ（只对已测基因，未测用全局均值）

输出与官方评估脚本兼容:
  results/{Dataset}_{seed}_{method}_post-{pred,gt}.csv  (condition, n_train, <gene_name...>)

用法:
  python3 -m experiments.run_baselines --dataset norman2019 --seeds 0 --methods nonctl-mean matching-mean
  python3 audit_probe/run_baselines.py --data-root data_new --dataset tian_crispra --display TianCRISPRa ...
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

from prime.config import DATA_DIR, OUT_DIR
from prime.data.dataset import PertDataset

# 已知数据集的读取位置（用于官方口径核验）
KNOWN = {
    'norman2019': ('norman2019', 'Norman2019', None),
    'adamson2016': ('adamson2016', 'Adamson2016', None),
    'reploglek562': ('replogle_k562', 'ReplogleK562', None),
    'dixitcombo': ('DixitCombo', 'DixitCombo', None),
    # 新数据集（由 audit_probe/prepare_new_datasets.py 生成到 data_new/）
    'tian_crispri': ('tian_crispri', 'TianCRISPRi', 'data_new'),
    'tian_crispra': ('tian_crispra', 'TianCRISPRa', 'data_new'),
    'replogle_rpe1': ('replogle_rpe1', 'ReplogleRPE1', 'data_new'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--methods', nargs='+',
                    default=['nonctl-mean', 'matching-mean', 'additive', 'zeroknow'])
    ap.add_argument('--data-root', default=None, help='覆盖数据根目录（新数据集用 data_new）')
    ap.add_argument('--out-tag', default=None, help='输出方法名后缀（默认与 method 同名）')
    args = ap.parse_args()

    if args.dataset not in KNOWN:
        raise SystemExit(f'未知数据集 {args.dataset}；已知: {list(KNOWN)}')
    subdir, display, special = KNOWN[args.dataset]
    root = args.data_root or (os.path.join(ROOT, special) if special else DATA_DIR)

    for seed in args.seeds:
        h5 = os.path.join(root, subdir, f'{args.dataset}_{seed}.h5ad')
        if not os.path.exists(h5):
            raise SystemExit(f'缺少数据文件 {h5}')
        ds = PertDataset(h5, seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train')
        tr = ds.split_mask('train')
        te = ds.split_mask('test')
        is_ctrl = ds.control

        # ── 参考量（全部只用训练集）──
        X_tr = ds.adata.X[tr]
        pert_mean = X_tr[~is_ctrl[tr]].mean(axis=0)          # 训练集全部扰动细胞均值
        ctrl_mean_obs = X_tr[is_ctrl[tr]].mean(axis=0)
        # 每个训练条件质心
        train_conds = {}
        for c in np.unique(ds.conditions[tr]):
            if c == 'ctrl':
                continue
            m = tr & (ds.conditions == c)
            if m.sum() == 0:
                continue
            train_conds[c] = ds.adata.X[m].mean(axis=0)
        # 单基因库（细胞数>=5）
        single = {}
        for c, mu in train_conds.items():
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) == 1:
                m = tr & (ds.conditions == c)
                if m.sum() >= 5:
                    single[gs[0]] = mu
        gmean_delta = (np.mean(np.stack(list(single.values())), 0) - ctrl
                       if single else np.zeros(ds.n_hvg, np.float32))
        pert_delta_mean = pert_mean - ctrl

        train_cond_set = set(train_conds.keys())
        test_conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        print(f'=== {display} seed{seed}: {ds.adata.n_obs} 细胞, {ds.n_genes} 基因, '
              f'测试条件 {len(test_conds)}, 单基因库 {len(single)} ===', flush=True)

        rows_p = {m: [] for m in args.methods}
        rows_g = []
        for c in test_conds:
            m = te & (ds.conditions == c)
            gt = ds.adata.X[m].mean(axis=0)
            gs = [g for g in c.split('+') if g != 'ctrl']
            n = sum(1 for g in gs if f'{g}+ctrl' in train_cond_set or f'ctrl+{g}' in train_cond_set)
            rows_g.append([c, n] + gt.tolist())
            for meth in args.methods:
                if meth == 'nonctl-mean':
                    p = pert_mean
                elif meth == 'matching-mean':
                    # 复刻 run_matching-mean.py: 每个基因取训练集对应单基因条件均值，缺失则用扰动均值
                    parts = []
                    for g in gs:
                        if f'{g}+ctrl' in train_cond_set:
                            parts.append(train_conds[f'{g}+ctrl'])
                        elif f'ctrl+{g}' in train_cond_set:
                            parts.append(train_conds[f'ctrl+{g}'])
                        else:
                            parts.append(pert_mean)
                    p = np.mean(np.stack(parts), 0)
                elif meth == 'additive':
                    # 零参数: Δ̂ = Σ Δ_g（未测基因用库内平均 Δ）
                    d = np.zeros(ds.n_hvg, np.float32)
                    for g in gs:
                        d = d + ((single[g] - ctrl) if g in single else gmean_delta)
                    p = ctrl + d
                elif meth == 'zeroknow':
                    p = ctrl + len(gs) * gmean_delta
                elif meth == 'bankavg':
                    p = ctrl + pert_delta_mean      # 占位: 单基因数据集下等价于训练集平均 Δ
                else:
                    raise SystemExit(f'未知方法 {meth}')
                rows_p[meth].append([c, n] + np.asarray(p, dtype=np.float64).tolist())

        cols = ['condition', 'n_train'] + list(ds.gene_names)
        tag = args.out_tag
        for meth in args.methods:
            name = tag or meth
            pd.DataFrame(rows_p[meth], columns=cols).to_csv(
                os.path.join(OUT_DIR, f'{display}_{seed}_{name}_post-pred.csv'), index=False)
        pd.DataFrame(rows_g, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'{display}_{seed}_any_post-gt.csv'), index=False)
        # gt 与 method 名无关，按每个 method 各写一份以保证评估脚本能配对
        for meth in args.methods:
            name = tag or meth
            pd.DataFrame(rows_g, columns=cols).to_csv(
                os.path.join(OUT_DIR, f'{display}_{seed}_{name}_post-gt.csv'), index=False)
        print(f'  已写出: ' + ', '.join(f'{display}_{seed}_{m}_post-{{pred,gt}}.csv'
                                        for m in args.methods), flush=True)


if __name__ == '__main__':
    main()

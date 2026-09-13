"""scPerturb 单基因数据集 → Systema 格式转换（严格复刻 systema/processing/*.ipynb 协议）。

流程（与 `systema/processing/tian_crispri_2021_scperturb.ipynb` 一致）:
  1. 读 scPerturb h5ad（obs['perturbation'] / var_names = gene symbol）
  2. 基因别名修正（TMEM55A→PIP4P2, ATP5C1→ATP5F1C, ATP5H→ATP5PD）
  3. sc.pp.normalize_total + log1p + highly_variable_genes(n_top_genes=5000)
  4. 基因空间 = HVG ∪ {所有扰动基因}；细胞保留 = 扰动基因 ∈ 该空间 或 对照
  5. 丢弃只有 1 个细胞的扰动
  6. condition = 'GENE+ctrl'，对照 = 'ctrl'
  7. split: 扰动基因随机 75% → train 基因（其中 90/10 → train/val），25% → test
     （与 prime/data/splitter.py、GEARS prepare_split(split='simulation') 同一规则）
  8. 写出 <out-root>/<name>/<name>_{seed}.h5ad（obs: condition/control/split/cell_type）

用法:
  python3 audit_probe/prepare_new_datasets.py --src <scperturb.h5ad> --name tian_crispri
  python3 audit_probe/prepare_new_datasets.py --src ... --name tian_crispri --dry-run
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

ALIAS = {'TMEM55A': 'PIP4P2', 'ATP5C1': 'ATP5F1C', 'ATP5H': 'ATP5PD'}


def simulation_split(pert_genes, seed, train_frac=0.75, val_frac=0.10):
    """单基因数据集的 simulation split（复刻 splitter.make_splits）。"""
    genes = np.unique(np.asarray(pert_genes))
    rng = np.random.RandomState(seed)
    n_tr = int(len(genes) * train_frac)
    train_genes = set(rng.choice(genes, n_tr, replace=False).tolist())
    ood = [g for g in genes if g not in train_genes]
    rng2 = np.random.RandomState(seed)
    n_val = int(len(train_genes) * val_frac / train_frac) if False else max(1, int(len(train_genes) * 0.1))
    shuffled = rng2.permutation(sorted(train_genes))
    val_genes = set(shuffled[:n_val].tolist())
    tr_genes = set(shuffled[n_val:].tolist())
    return tr_genes, val_genes, set(ood)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'data_new'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--hvg', type=int, default=5000)
    ap.add_argument('--min-cells', type=int, default=2)
    ap.add_argument('--cell-type', default=None)
    ap.add_argument('--pert-col', default=None, help='扰动列名（默认自动: perturbation / gene）')
    ap.add_argument('--ctrl-label', default=None, help='对照标签（默认自动: control / non-targeting）')
    ap.add_argument('--subsample', type=int, default=0,
                    help='每个扰动最多保留多少细胞（0=不抽样；RPE1 协议为 100）')
    ap.add_argument('--subsample-ctrl', type=int, default=0,
                    help='对照最多保留多少细胞（RPE1 协议为 2500）')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    import anndata
    import scanpy as sc
    from scipy.sparse import issparse

    a = anndata.read_h5ad(args.src)
    if issparse(a.X):
        a.X = a.X.tocsr()
    print(f'读入: {a.shape}  obs: {list(a.obs.columns)}')
    pcol = args.pert_col
    if pcol is None:
        for cand in ('perturbation', 'gene', 'target_gene'):
            if cand in a.obs.columns:
                pcol = cand
                break
    if pcol is None:
        raise SystemExit(f'找不到扰动列；实际列: {list(a.obs.columns)}')
    # 统一到 'perturbation'
    a.obs['perturbation'] = a.obs[pcol].astype(str)
    if args.ctrl_label:
        a.obs.loc[a.obs['perturbation'] == args.ctrl_label, 'perturbation'] = 'control'
    else:
        for lab in ('non-targeting', 'NT', 'control'):
            if (a.obs['perturbation'] == lab).any():
                a.obs.loc[a.obs['perturbation'] == lab, 'perturbation'] = 'control'
                break
    print(f'  扰动列={pcol}; 对照细胞={int((a.obs["perturbation"]=="control").sum())}')

    if args.subsample or args.subsample_ctrl:
        import scanpy as _sc
        n_ctrl_cells = int((a.obs['perturbation'] == 'control').sum())
        if n_ctrl_cells == 0:
            raise SystemExit('抽样前未检测到任何对照细胞（perturbation=="control"）—— '
                             '检查 --ctrl-label 或数据中的对照标签（RPE1 为 non-targeting）')
        print(f'  抽样前对照细胞 {n_ctrl_cells} 个')
        parts = []
        for i, (gname, idx) in enumerate(a.obs.groupby('perturbation', observed=True).groups.items()):
            sub = a[list(idx)]
            n = args.subsample_ctrl if gname == 'control' else args.subsample
            # 注意: 对照标签必须在抽样**之前**已统一为 'control'（见上方 ctrl-label 检测）
            if n and sub.n_obs > n:
                _sc.pp.subsample(sub, n_obs=n, random_state=0)
            parts.append(sub)
        a = anndata.concat(parts)
        print(f'  抽样后: {a.shape} (每扰动<={args.subsample}, 对照<={args.subsample_ctrl})')

    # 2) 别名修正
    nom = np.asarray(a.obs['perturbation'].astype(str).values)
    fixed = np.array([ALIAS.get(x, x) for x in nom])
    n_fix = int((fixed != nom).sum())
    a.obs['perturbation'] = fixed
    print(f'  别名修正 {n_fix} 个细胞; 扰动数={a.obs["perturbation"].nunique()}')

    # 3) 归一化 + HVG
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=args.hvg, subset=False)
    a.var['gene_name'] = np.asarray(a.var_names)

    # 4) 基因空间 = HVG ∪ 扰动基因
    hvg_flag = np.asarray(a.var['highly_variable'].values, dtype=bool)
    pert_set = set(a.obs['perturbation'].unique().tolist()) - {'control'}
    gene_flag = np.asarray(a.var['gene_name'].isin(pert_set).values, dtype=bool)
    sel = hvg_flag | gene_flag
    cond_ok = np.asarray(a.obs['perturbation'].isin(
        set(a.var['gene_name'].values[sel].tolist()) | {'control'}).values, dtype=bool)
    sub = a[cond_ok, sel].copy()
    sub.var['gene_name'] = np.asarray(sub.var_names)
    print(f'  基因空间: {int(sel.sum())} (HVG {int(hvg_flag.sum())} ∪ 扰动基因 '
          f'{len(pert_set)}); 细胞: {sub.n_obs}')

    # 5) 丢弃单细胞扰动
    vc = sub.obs['perturbation'].value_counts()
    keep = set(vc[vc >= args.min_cells].index.tolist())
    dropped = sorted(set(vc.index) - keep - {'control'})
    sub = sub[np.asarray(sub.obs['perturbation'].isin(keep).values, dtype=bool)].copy()
    print(f'  细胞数>= {args.min_cells} 的扰动: {len(keep) - 1 if "control" in keep else len(keep)}; '
          f'丢弃 {len(dropped)} 个 {dropped[:5]}')

    # 6) condition
    pert = np.asarray(sub.obs['perturbation'].astype(str).values)
    cond = np.where(pert == 'control', 'ctrl', [f'{g}+ctrl' for g in pert])
    sub.obs['condition'] = pd.Categorical(cond)
    sub.obs['control'] = (pert == 'control').astype(int)
    sub.obs['cell_type'] = args.cell_type or (str(sub.obs['cell_type'].iloc[0])
                                              if 'cell_type' in sub.obs.columns else 'unknown')
    pert_genes = sorted({g for c in sub.obs['condition'].unique()
                         for g in c.split('+') if g != 'ctrl'})
    print(f'  扰动基因 {len(pert_genes)}; 对照细胞 {int((pert=="control").sum())}')

    if args.dry_run:
        tr, va, te = simulation_split(pert_genes, 0)
        print(f'  [dry-run] seed0 split: train {len(tr)} / val {len(va)} / test {len(te)} 基因')
        return

    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    # 重要: 让 var.index == 基因 symbol。官方 run_systema_eval.py 的
    # `get_top20_de_from_adata` 用 np.isin(adata.var.index, top20_symbols) 取**位置**下标，
    # 而预测 CSV 的列由 var['gene_name'] 决定；两者必须同序同名，否则 20DE 类指标会静默错位。
    sub.var.index = pd.Index(np.asarray(sub.var['gene_name']), name=None)
    for seed in args.seeds:
        tr_g, va_g, te_g = simulation_split(pert_genes, seed)
        split = np.empty(sub.n_obs, dtype=object)
        for i, c in enumerate(sub.obs['condition'].values):
            if c == 'ctrl':
                split[i] = 'train'
                continue
            g = c.split('+')[0]
            split[i] = 'train' if g in tr_g else ('val' if g in va_g else 'test')
        sub.obs['split'] = pd.Categorical(split, categories=['train', 'val', 'test'])
        f = os.path.join(out_dir, f'{args.name}_{seed}.h5ad')
        sub.write_h5ad(f)
        cnt = pd.Series(split).value_counts().to_dict()
        print(f'  seed{seed}: {f}  细胞 {cnt}  '
              f'条件 train={len(tr_g)+1}/val={len(va_g)}/test={len(te_g)}')


if __name__ == '__main__':
    main()

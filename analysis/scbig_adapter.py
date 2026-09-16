"""scBIG 接入适配器：把本仓库的数据与本地先验转成 scBIG 期望的格式。

背景（2026-09-15 实测的网络与资源可得性）
────────────────────────────────────────────────────────────────
scBIG（ICML 2026, arXiv:2602.04901；代码 ref-code/scBIG）官方要求的输入：

| 资源 | 官方来源 | 本地状态 | 处理 |
|---|---|---|---|
| norman_additive_raw/{train,val,test}_filtered.h5ad | Google Drive | 不可达 | ✅ 本脚本自建（用**我们自己的 split**，保证可比） |
| genecompass_gene_embeddings_full.pkl (768-d) | Google Drive | 不可达 | ⚠️ 只能用**本地先验替代**（node2vec+共表达+PPI/GO） |
| 9606.protein.{info,links}.v12.0.txt.gz | Google Drive | ✅ 本地有 | ✅ 软链 |
| ReactomePathways.gmt.zip | Google Drive | 不可达 | ✅ 用 `--lambda_ot 0` 绕开 pathway OT 损失 |
| ESM2_pert_features.pt | Google Drive | 不可达 | ✅ 默认 cluster_type 不用 |
| precomputed DE genes JSON | Google Drive | 不可达 | ✅ 代码有 `compute_top_de_genes_inline` 回退 |

网络实测：arxiv.org ✓ / pypi.org ✓ / raw.githubusercontent.com ✓ /
          **drive.google.com ✗ / huggingface.co ✗（Network unreachable）**

⚠️ **保真度声明**：替代 GeneCompass 后跑出的是
   "scBIG 架构 + 本地基因嵌入"，**不等于发表版本的 scBIG**，论文中必须如此标注。
   若能拿到官方资源（手动放入 resources/），本脚本的产物可原样替换。

用法:
  python3 -u analysis/scbig_adapter.py --seed 0 --split-json prime/data/splits/norman2019_seed0_v2.json
"""
import argparse
import json
import os
import pickle
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SCBIG = os.path.join(ROOT, 'ref-code', 'scBIG')
PPI_DIR = '/workspace/data/prior_knowledge'
H5 = {'norman2019': '/workspace/systema/data/norman2019/norman2019_{seed}.h5ad',
      'dixitcombo': '/workspace/systema/data/DixitCombo/dixit_combo_{seed}.h5ad'}


def build_embeddings(out_pkl, feat_dim_note=True):
    """用本地先验构造 genecompass 格式的嵌入 pickle。

    格式（scbig/clustering/grc.py:load_genecompass 与 models/_gcae_impl.py）:
        {'gene_symbol_embeddings': {symbol: np.ndarray(d)},
         'gene_embeddings': {}, 'symbol_to_ensembl': {}, 'embedding_dim': d}
    """
    import anndata
    from prime.data.dataset import PertDataset
    from prime.data.features import build_features

    ds = PertDataset(H5['norman2019'].format(seed=0), seed=0, device='cpu')
    F, _ = build_features(ds, cache_dir=os.path.join(ROOT, 'graphs'), augment=True)
    names = list(ds.ext_gene_names)
    d = F.shape[1]
    store = {g: F[i].astype(np.float32) for i, g in enumerate(names)}
    with open(out_pkl, 'wb') as f:
        pickle.dump(dict(gene_symbol_embeddings=store, gene_embeddings={},
                         symbol_to_ensembl={}, embedding_dim=d,
                         _provenance='LOCAL_SUBSTITUTE(node2vec64+coexprPC64+A_ppi·F+A_go·F+deg2)'
                                     ' instead of GeneCompass(768d); see analysis/scbig_adapter.py'),
                    f)
    print(f'  [嵌入] {out_pkl}: {len(store)} 基因 × {d} 维（本地先验替代 GeneCompass）')
    del ds
    return d


def build_h5ad(seed, split_json, out_dir):
    """按 scBIG 期望的 obs 字段输出 train/val/test h5ad。

    期望字段: condition（对照标记为 'control'）、cell_line、is_control。
    """
    import anndata
    from prime.data.dataset import PertDataset
    os.makedirs(out_dir, exist_ok=True)
    ds = PertDataset(H5['norman2019'].format(seed=seed), seed=seed,
                     device='cpu', split_json=split_json)
    ad = ds.adata
    cond = np.asarray(ad.obs['condition'].astype(str).values)
    is_ctrl = (cond == 'ctrl')
    cond_out = np.where(is_ctrl, 'control', cond)
    ad.obs['condition'] = cond_out
    ad.obs['is_control'] = is_ctrl.astype(np.int64)
    ad.obs['cell_line'] = 'K562'
    # scBIG 训练需要 pert1/pert2 列（对照填 'ctrl'）；缺失会在 run_training 里 KeyError
    p1s, p2s = [], []
    for c in cond_out:
        gs = [x for x in str(c).split('+') if x != 'ctrl' and x != 'control']
        p1s.append(gs[0] if len(gs) > 0 else 'ctrl')
        p2s.append(gs[1] if len(gs) > 1 else 'ctrl')
    ad.obs['pert1'] = p1s
    ad.obs['pert2'] = p2s
    # scBIG 的 GRC/PPI/GeneCompass 全部按 **gene symbol** 对齐；
    # 本仓库 h5ad 的 var.index 是 Ensembl ID → 必须换成 symbol，
    # 否则 PPI 图建不起来（实测 PPI density improvement = 0.00x）
    if 'gene_name' in ad.var.columns:
        ad.var['ensemble_id'] = list(ad.var.index)
        ad.var.index = list(ad.var['gene_name'].astype(str))
        ad.var_names_make_unique()
        print(f'  [var] index 已改为 gene symbol（保留 ensemble_id 列）')
    # scBIG 的评估需要一个对照参考；本仓库的 split 把 ctrl 只放在 train，
    # 故把对照细胞同时并入 val/test（对照是无扰动参考，预测任务中恒可用，不构成泄漏）
    ctrl_mask = np.asarray(ds.control)
    for split in ('train', 'val', 'test'):
        m = (ds.split == split)
        if split != 'train':
            m = m | ctrl_mask
        sub = ad[m].copy()
        fn = os.path.join(out_dir, f'norman_{split}_filtered.h5ad')
        sub.write_h5ad(fn)
        n_ctrl = int((sub.obs['condition'] == 'control').sum())
        print(f'  [{split}] {sub.shape[0]} 细胞 × {sub.shape[1]} 基因 '
              f'（对照 {n_ctrl}，条件 {sub.obs["condition"].nunique()}）→ {os.path.basename(fn)}')
    del ds
    return True


def link_ppi(res_dir):
    os.makedirs(res_dir, exist_ok=True)
    for src, dst in [(f'{PPI_DIR}/9606.protein.links.v12.0.txt.gz',
                      f'{res_dir}/9606.protein.links.v12.0.txt.gz'),
                     (f'{PPI_DIR}/9606.protein.aliases.v12.0.txt.gz',
                      f'{res_dir}/9606.protein.info.v12.0.txt.gz')]:
        if os.path.exists(dst) or not os.path.exists(src):
            continue
        try:
            os.symlink(src, dst)
            print(f'  [PPI] 软链 {os.path.basename(dst)} → {src}')
        except OSError as e:
            print(f'  [PPI] 链接失败: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-json', default=os.path.join(
        ROOT, 'prime/data/splits/norman2019_seed0_v2.json'))
    ap.add_argument('--skip-emb', action='store_true')
    ap.add_argument('--tag', default='oursplit', help='B 线输出子目录后缀（避免覆盖官方数据）')
    args = ap.parse_args()
    if not os.path.isdir(SCBIG):
        print(f'找不到 scBIG 仓库: {SCBIG}')
        return
    res = os.path.join(SCBIG, 'resources')
    raw = os.path.join(SCBIG, 'data', f'norman_additive_{args.tag}_raw')
    print(f'输出目录: {raw}')
    print('=== 1) 本地先验 → genecompass 格式嵌入 ===')
    if not args.skip_emb:
        build_embeddings(os.path.join(res, 'genecompass_gene_embeddings_full.pkl'))
    print('=== 2) PPI 资源软链 ===')
    link_ppi(res)
    print('=== 3) 我们的 split → scBIG h5ad 格式 ===')
    build_h5ad(args.seed, args.split_json, raw)
    print('\n下一步（官方资源不可得时）:')
    print(f'  RESOURCE_DIR={res} RAW_DATA_DIR={raw} bash {SCBIG}/scripts/prepare_norman_grc.sh')
    print(f'  # 训练时加 --lambda_ot 0 绕开 Reactome pathway 损失')


if __name__ == '__main__':
    main()

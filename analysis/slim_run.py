"""把 SLIM 接到本仓库的划分上运行（复用 SLIM 的原始模型代码）。

SLIM 模型:  Y = G @ W @ P.T + b
  G = 表达谱的低秩基（PCA，K 维）      P = 每个扰动的基因嵌入（STRING node2vec）
  W = 闭式 Ridge 解（嵌入空间 → 基系数）   b = 逐基因偏置

本脚本实现 SLIM 的 `DatasetAdapter` 接口（8 个方法），使 SLIM 的
`BilinearComboModel` 能直接在我们的 Norman2019 + Systema 划分上训练/推理，
产出 Systema 格式的预测 CSV，从而可与 CARE / PRIME-F1 / GEARS 同表比较。

用法: python3 -u analysis/slim_run.py --seed 0 --K 10 --lambda-reg 0.1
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
sys.path.insert(0, os.path.join(ROOT, 'ref-code', 'SLIM', 'src'))
# `import slim` 会连带导入其 GEARS 适配器（from gears import PertData）；
# 本机已有 GEARS 仓库，加进路径即可，无需 pip 安装
sys.path.insert(0, '/workspace/GEARS')

from prime.config import DATA_DIR, OUT_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402
from slim.config import SlimConfig  # noqa: E402
from slim.datasets.base import DatasetAdapter  # noqa: E402
from slim.model_combo import BilinearComboModel  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')


class PrimeDatasetAdapter(DatasetAdapter):
    """把本仓库的 PertDataset（含 Systema split 标注）适配成 SLIM 的数据接口。"""

    condition_col = 'condition'
    control_tag = 'ctrl'

    def __init__(self, h5=None, seed=0, device='cpu', ds=None):
        self._ds = ds if ds is not None else PertDataset(h5, seed=seed, device=device)
        self._label = np.asarray(self._ds.conditions, dtype=object)

    def load(self):
        return self

    @property
    def adata(self):
        return self._ds.adata

    def _perts(self, split):
        m = self._ds.split == split
        return [c for c in np.unique(self._label[m]) if c != 'ctrl']

    def train_perts(self):
        return self._perts('train')

    def val_perts(self):
        return self._perts('val')

    def test_perts(self):
        return self._perts('test')

    def format_condition(self, pert):
        return pert                       # 标签与 obs['condition'] 逐字相同


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--lambda-reg', type=float, default=0.1)
    ap.add_argument('--tag', default='slim')
    ap.add_argument('--split-json', default=None)
    args = ap.parse_args()

    ds_probe = PertDataset(H5.format(seed=args.seed), seed=args.seed, device='cpu',
                           split_json=args.split_json)
    label = np.asarray(ds_probe.conditions, dtype=object)
    adata = ds_probe.adata
    genes = list(ds_probe.gene_names)
    ctrl = ds_probe.ctrl_mean('train')
    print(f'=== SLIM | Norman2019 seed{args.seed} | K={args.K} λ={args.lambda_reg} ===')
    print(f'  adata: {adata.shape}; 基因轴 {len(genes)}; 对照细胞 '
          f'{int((label == "ctrl").sum())}', flush=True)

    a = PrimeDatasetAdapter(ds=ds_probe)
    # 组合模型只支持 bias_method ∈ {'two_bias','shared'}（'train_mean' 是单基因模型用的）
    cfg = SlimConfig(K=args.K, lambda_reg=args.lambda_reg,
                     condition_col='condition', control_tag='ctrl',
                     bias_method='two_bias')
    model = BilinearComboModel(EMB, cfg)
    print('  拟合（闭式 Ridge，秒级）...', flush=True)
    model.fit(a)

    test_perts = a.test_perts()
    print(f'  推理 {len(test_perts)} 个测试条件...', flush=True)
    preds = model.predict(test_perts)

    te = ds_probe.split_mask('test')
    rows_p, rows_g = [], []
    for c in test_perts:
        m = te & (label == c)
        if int(m.sum()) < 5:
            continue
        gs = [gg for gg in str(c).split('+') if gg != 'ctrl']
        n = sum(1 for gg in gs if gg in ds_probe.gene2idx)
        p = np.asarray(preds[c], np.float64).reshape(-1)
        if p.shape[0] != len(genes):
            p = p[:len(genes)] if p.shape[0] > len(genes) else np.pad(
                p, (0, len(genes) - p.shape[0]), constant_values=np.nan)
        rows_p.append([c, n] + p.tolist())
        rows_g.append([c, n] + ds_probe.adata.X[m].mean(0).tolist())
    cols = ['condition', 'n_train'] + genes
    pd.DataFrame(rows_p, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'Norman2019_{args.seed}_{args.tag}_post-pred.csv'), index=False)
    pd.DataFrame(rows_g, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'Norman2019_{args.seed}_{args.tag}_post-gt.csv'), index=False)
    print(f'  写出 {len(rows_p)} 个条件的预测（tag={args.tag}）')


if __name__ == '__main__':
    main()

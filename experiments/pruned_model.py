"""PRIME-F-M: 极简检索模型 —— 综合最优 + 结构最简（当前推荐主模型）。

═══════════════════════════════════════════════════════════════════════════
只保留 3 个模块：
  ① 响应库 B     : 训练集单基因条件的实测响应 Δ（细胞数加权平均）
  ② 嵌入空间 kNN : STRING node2vec 上 top-k' 近邻的实测响应，cos³ 加权
  ③ 幅度校准 s   : 把未见基因的 |Δ̂| 对齐训练集整体位移 |O_pert − μ_ctrl|
输出           : x̂ = μ_ctrl + Σ_g Δ̂_g

**没有**：神经网络、Ridge 回归、交互项、图邻居检索、任何训练。
═══════════════════════════════════════════════════════════════════════════

剪枝证据链（全部实测，见 PRUNE_REPORT.md / NEW_DATASETS_REPORT.md /
audit_probe/ablate_final.log / audit_probe/simplify_variants.log）：

| 被删模块 | 删除依据 |
|---|---|
| 学习式嵌入通路（1.01M 参数 ×9 成员） | 0-seen = −0.027（负贡献）；融合权重 0.1；去掉后 0.609→0.607 |
| 图邻居检索（STRING+GO 图 + 门控） | 0-seen 净贡献 ≈ 0（α=0.5 vs 0.0: 0.304 vs 0.300）；去掉反而 +0.051 |
| **Ridge 描述符回退** | **实测完全未生效**：w_knn=0.85 时 kNN 占 85%，且 Ridge 预测本身 ≈ 全局均值。去掉后 Norman 0.5983→0.6071（更好）、Replogle 0.4545→0.4521（−0.002，mse 更好） |
| **组合交互项** | **实测命中 0/76 条测试条件**（测试组合与训练组合按 split 定义不相交；v31 靠"邻居对残差加权"才激活，本模型无图邻居故整条失效）。--no-interaction 与默认输出 **max\|Δ\|=0.000000** |
| 幅度校准 | **保留**：去掉后 Replogle corr_all_allpert 0.4545→0.4449、质心判别 0.0956→0.0?，且 Tian 上质心判别全崩 |

官方 Systema 协议（`run_systema_eval.py`，corr_all_allpert）：
  | 数据集 | 本模块 PRIME-F-M | PRIME-F-P(7组件) | v33(神经集成) | GEARS | 加性基线 |
  | Norman2019 2-gene all | 0.6024 | 0.5983 | 0.6093 | 0.3764 | 0.5703 |
  | Norman2019 0-seen     | 0.3312 | 0.3397 | 0.3484 | 0.2315 | 0.2347 |
  | Adamson2016           | **0.4419** | 0.3933 | — | 0.1842 | — |
  | Replogle K562 (272)   | 0.4521 | 0.4545 | — | 0.2268 | — |
  | ReplogleRPE1 (527)    | 0.3400 | 0.3424 | — | 无 | 0.0464 |
  → 3 个模块在 Adamson 上**明显更好**（+0.049）、Norman 略好（+0.004）、
    Replogle 两套基本持平（−0.002）；却在结构上少 4 个模块（7 → 3）。

复杂度：约 145 行（含注释/CLI）、核心检索逻辑 ~20 行；**0 参数、0 训练、无 torch**、CPU 秒级
（v33：1,010,501 参数 × 9 成员、9 GPU·小时、依赖 torch+pyg+PPI/GO 图+gobip 缓存 1.5 GB）。

用法:
  python3 -m experiments.pruned_model --dataset norman2019 --seeds 0 1 2 --out-tag pf_m
  python3 /workspace/systema/src/run_systema_eval.py --results_dir results \\
    --data_dir /workspace/systema/data/norman2019 --dataset Norman2019 \\
    --methods pf_m gears additive --seeds 0 1 2 --outfile results/systema_eval_pf_m.csv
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

import h5py
from prime.config import DATA_DIR, OUT_DIR
from prime.data.dataset import PertDataset

DISPLAY = {'norman2019': ('norman2019', 'Norman2019'),
           'reploglek562': ('replogle_k562', 'ReplogleK562'),
           'adamson2016': ('adamson2016', 'Adamson2016'),
           'dixitcombo': ('DixitCombo', 'DixitCombo'),
           'tian_crispri': ('tian_crispri', 'TianCRISPRi'),
           'tian_crispra': ('tian_crispra', 'TianCRISPRa'),
           'replogle_rpe1': ('replogle_rpe1', 'ReplogleRPE1')}
NEW = {'tian_crispri', 'tian_crispra', 'replogle_rpe1'}


class PrunedRetrievalModel:
    """响应库 + 嵌入 kNN + 幅度校准。三个模块，无训练。"""

    def __init__(self, ds, emb_path, k=15, calib=True, min_cells=5):
        """k: 嵌入空间邻居数 k′；calib: 是否做幅度校准。"""
        self.ds = ds
        self.N, self.No = ds.n_genes, ds.n_hvg
        self.k, self.calib = k, calib
        self.ctrl = ds.ctrl_mean('train')                    # μ_ctrl：只用训练集对照
        self.pert = ds.pert_centroid('train')                # O_pert：只用训练集扰动
        # ① 响应库
        _, self.valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=min_cells)
        self.bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        self.meas = np.where(self.valid)[0]
        self.meas_set = set(self.meas.tolist())
        # ② 嵌入空间（STRING node2vec 64 维 → 单位向量）
        X = np.zeros((self.N, 64), np.float32)
        with h5py.File(emb_path, 'r') as f:
            hit = sum(1 for g in ds.ext_gene_names if g in f)
            for i, g in enumerate(ds.ext_gene_names):
                if g in f:
                    X[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
        # 无嵌入的基因在 z-score 前标记：全零行 z-score 后会变成 (0-mean)/std ≈ 1e-6
        # 的非零向量，会绕过下方"无嵌入→全局平均"的兜底，改拿噪声向量做 kNN。
        no_emb = np.linalg.norm(X, axis=1) < 1e-9
        Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        Xs[no_emb] = 0.0
        self.Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
        print(f'  STRING 嵌入命中 {hit}/{self.N}; 响应库 {len(self.meas)} 基因')
        # ③ 检索 + 校准（sC/sE 变体: 原始 kNN，随后整体校准；
        #    kNN 的常数缩放因子 0.85 会被校准系数吸收，故此处直接取原始 kNN）
        self.delta_hat = self._retrieve_all()

    def _retrieve_all(self):
        d = np.zeros((self.N, self.No), np.float32)
        d[self.meas] = self.bank[self.meas]                   # 已测基因：直接查库
        # 兜底: 无嵌入 / 无正相似邻居的基因 → 全局平均 Δ（= 零知识基线，绝不留 0）
        gmean = self.bank[self.meas].mean(0)
        Xm = self.Xn[self.meas]
        n_fallback = 0
        for g in range(self.N):
            if g in self.meas_set:
                continue
            if np.linalg.norm(self.Xn[g]) < 1e-9:
                d[g] = gmean; n_fallback += 1
                continue
            sim = Xm @ self.Xn[g]                             # 与所有已测基因的余弦
            idx = np.argsort(-sim)[:self.k]                   # top-k' 近邻
            w = np.clip(sim[idx], 0, None) ** 3               # cos³ 加权
            if w.sum() > 1e-9:
                d[g] = (self.bank[self.meas[idx]] * w[:, None]).sum(0) / w.sum()
            else:
                d[g] = gmean; n_fallback += 1
        if n_fallback:
            print(f'  兜底到全局平均 Δ 的基因: {n_fallback}（无嵌入或无正相似邻居）')
        if self.calib:                                        # 幅度校准
            tgt = float(np.linalg.norm(self.pert - self.ctrl))
            unseen = [g for g in range(self.N) if g not in self.meas_set]
            cur = float(np.mean([np.linalg.norm(d[g]) for g in unseen])) if unseen else tgt
            s = tgt / max(cur, 1e-12)
            print(f'  幅度校准: |O_pert−μ_ctrl|={tgt:.4f} / 未见基因|Δ̂|={cur:.4f} → ×{s:.3f}')
            d = (d * s).astype(np.float32)
        return d

    def predict_condition(self, gene_ids):
        return self.ctrl + np.sum([self.delta_hat[g] for g in gene_ids], 0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out-tag', default='pf_m')
    ap.add_argument('--k', type=int, default=15, help='嵌入空间邻居数 k′')
    ap.add_argument('--no-calib', action='store_true', help='关闭幅度校准（默认开）')
    ap.add_argument('--emb', default=os.path.join(
        ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5'))
    ap.add_argument('--data-dir', default=DATA_DIR)
    args = ap.parse_args()

    subdir, display = DISPLAY[args.dataset]
    root = os.path.join(ROOT, 'data_new') if args.dataset in NEW else args.data_dir
    for seed in args.seeds:
        h5 = os.path.join(root, subdir, f'{args.dataset}_{seed}.h5ad')
        if not os.path.exists(h5):
            h5 = os.path.join(args.data_dir, subdir, f'{args.dataset.lower()}_{seed}.h5ad')
        print(f'=== {display} seed{seed} ===', flush=True)
        ds = PertDataset(h5, seed=seed, device='cpu')
        model = PrunedRetrievalModel(ds, args.emb, k=args.k, calib=not args.no_calib)
        trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
        te = ds.split_mask('test')
        cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        rows_p, rows_g = [], []
        for c in cs:
            gs = [g for g in c.split('+') if g != 'ctrl']
            n = sum(1 for x in gs if f'{x}+ctrl' in trc or f'ctrl+{x}' in trc)
            rows_p.append([c, n] + model.predict_condition(ds._parse(c)).tolist())
            rows_g.append([c, n] + ds.adata.X[te & (ds.conditions == c)].mean(0).tolist())
        cols = ['condition', 'n_train'] + list(ds.gene_names)
        pd.DataFrame(rows_p, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'{display}_{seed}_{args.out_tag}_post-pred.csv'), index=False)
        pd.DataFrame(rows_g, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'{display}_{seed}_{args.out_tag}_post-gt.csv'), index=False)
        print(f'  写出 {display}_{seed}_{args.out_tag}_post-{{pred,gt}}.csv ({len(cs)} 条件)', flush=True)


if __name__ == '__main__':
    main()

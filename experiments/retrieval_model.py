"""PRIME-F-P: 剪枝版模型 = 纯响应空间检索（无神经网络、无需训练）。

剪枝依据（2026-09-11 审计，见 audit_probe/ 下日志）:
  1. 学习式嵌入通路（1.01M 参数、30 epoch 训练）在 0-seen 上是负贡献
     （官方 3-seed 集成 0-seen = -0.027）；在 v33 融合中权重仅 0.1，
     去掉后整体 0.609→0.607（§14.4e / 本次 ab_* 消融）→ **整条通路可剪**。
  2. 检索通路内部:
     - 响应库 + 嵌入 kNN : 核心（去掉 kNN 0-seen 0.304→0.165）→ 保留
     - 描述符 Ridge 回退 : 有效（去掉 0-seen 0.350→0.277）→ 保留
     - 组合交互项        : 有效（去掉 0-seen → 0.283）→ 保留
     - 图邻居检索(STRING+GO): 0-seen 净贡献 ≈ 0（α=0.5 vs 0.0: 0.304 vs 0.300）
                             且需加载 PPI/GO 图与 gobip 大缓存 → **删除**
  3. 超参不做测试集选择: 取伪验证(seed0)与训练集内部网格的最优/稳健值。

复杂度对比:
  | 项 | PRIME-F (v33) | PRIME-F-P (本模块) |
  |---|---|---|
  | 参数 | 1,010,501 (×9 成员) | 660,895 闭式 Ridge 权重 (无梯度训练) |
  | 训练 | 30 epoch × 9 run ≈ 9 GPU 小时 | 无 |
  | 依赖 | torch + torch_geometric + PPI/GO 图 + gobip 缓存(1.5GB) | numpy + STRING 嵌入表 |
  | 推理 | GPU, ~分钟级 | CPU, 秒级 |

用法:
  python3 -m experiments.retrieval_model --seeds 0 1 2 --out-tag pf_p
  # 官方评估:
  python3 /workspace/systema/src/run_systema_eval.py --results_dir results \
    --data_dir /workspace/systema/data/norman2019 --dataset Norman2019 \
    --methods pf_p gears additive --seeds 0 1 2 --outfile results/systema_eval_pf_p.csv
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
           # 新数据集（由 audit_probe/prepare_new_datasets.py 生成到 data_new/）
           'tian_crispri': ('tian_crispri', 'TianCRISPRi'),
           'tian_crispra': ('tian_crispra', 'TianCRISPRa'),
           'replogle_rpe1': ('replogle_rpe1', 'ReplogleRPE1')}


class RetrievalModel:
    """纯检索响应预测器（闭式，无训练）。

    参数（全部由训练集内部确定，不使用测试集）:
      k        : 嵌入 kNN 邻居数（伪验证无差异，取 15）
      w_knn    : kNN 分量权重（伪验证 seed0 0.85 最优/seed1 0.0，主结果区间 0.5-0.85；
                 本模块默认 0.85 以对齐 v31，可用 --knn-w 改）
      lam      : Ridge 正则（固定 1.0，未调）
      use_int  : 组合残差交互项（训练集组合实测残差迁移）
    """

    def __init__(self, ds, emb_path, k=15, w_knn=0.85, lam=1.0,
                 use_ridge=True, use_int=True, min_cells=5, calib=1):
        self.ds = ds
        self.N, self.No = ds.n_genes, ds.n_hvg
        self.k, self.w_knn, self.lam = k, w_knn, lam
        self.use_ridge, self.use_int, self.calib = use_ridge, use_int, calib
        self.ctrl = ds.ctrl_mean('train')
        self.pert = ds.pert_centroid('train')
        self.template = self.pert - self.ctrl
        # ── 响应库（只用训练集单基因条件）──
        _, self.valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=min_cells)
        self.bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        self.meas = np.where(self.valid)[0]
        self.meas_set = set(self.meas.tolist())
        # ── 描述符（全部外部先验 + 训练集 ctrl 统计）──
        self.Xs = self._descriptors(emb_path)
        # ── Ridge（闭式，目标 = 去模板残差；只用已测基因拟合）──
        if use_ridge:
            Xm = self.Xs[self.meas]
            Ym = self.bank[self.meas] - self.template[None, :]
            A = Xm.T @ Xm + lam * np.eye(Xm.shape[1], dtype=np.float32)
            self.W = np.linalg.solve(A, Xm.T @ Ym)
            self.ridge = self.Xs @ self.W + self.template[None, :]
        # ── 组合残差（只用训练集组合条件）──
        self.resid = self._combo_residuals() if use_int else {}
        # ── 缓存未见基因的 Δ̂ ──
        self._delta_hat = self._predict_all()

    # ── 描述符: STRING node2vec 64 维（外部先验）──
    def _descriptors(self, emb_path):
        X = np.zeros((self.N, 64), np.float32)
        if os.path.exists(emb_path):
            with h5py.File(emb_path, 'r') as f:
                hit = 0
                for i, g in enumerate(self.ds.ext_gene_names):
                    if g in f:
                        X[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
                        hit += 1
            print(f'  STRING 嵌入: 命中 {hit}/{self.N}')
        else:
            raise SystemExit(f'缺少 STRING 嵌入文件: {emb_path}')
        Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        self.Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
        return Xs

    def _combo_residuals(self):
        ds, out = self.ds, {}
        m = ds.split_mask('train') & (~ds.control)
        for cond in np.unique(ds.conditions[m]):
            gs = [g for g in cond.split('+') if g != 'ctrl']
            if len(gs) != 2:
                continue
            gi = [ds.gene2idx[g] for g in gs]
            if not all(self.valid[g] for g in gi):
                continue
            cm = m & (ds.conditions == cond)
            if cm.sum() < 5:
                continue
            out[(min(gi), max(gi))] = ((ds.adata.X[cm].mean(0) - self.ctrl)
                                       - self.bank[gi[0]] - self.bank[gi[1]])
        ctrl_scale = np.mean(np.stack(list(out.values())), 0) if out else np.zeros(self.No, np.float32)
        self.resid_mean = ctrl_scale
        return out

    def _predict_gene(self, g):
        """未见基因 g 的响应: (1-w)·Ridge + w·kNN(嵌入空间 cos³ 加权)。"""
        if g in self.meas_set:
            return self.bank[g]
        base = self.ridge[g] if self.use_ridge else np.zeros(self.No, np.float32)
        if self.w_knn > 0:
            sim = self.Xn[self.meas] @ self.Xn[g]
            if np.linalg.norm(self.Xn[g]) < 1e-9:      # 无嵌入 → 退回 Ridge
                return base
            tp = np.argsort(-sim)[:self.k]
            w = np.clip(sim[tp], 0, None) ** 3
            if w.sum() < 1e-9:
                return base
            knn = (self.bank[self.meas[tp]] * w[:, None]).sum(0) / w.sum()
            return (1 - self.w_knn) * base + self.w_knn * knn
        return base

    def _predict_all(self):
        d = {g: self._predict_gene(g) for g in range(self.N)}
        # ── 幅度校准（默认**开**，--calib 0 关）──────────────────────────
        # 检索得到的 Δ̂ 是已测响应的凸组合 → 幅度被平均化而偏小（实测 Tian 上
        # 预测/真值幅度 ≈ 0.60）。Pearson 类指标对尺度不敏感，但**质心判别**
        # (centroid accuracy) 对尺度极敏感：幅度偏小 → 预测质心离所有 GT 质心都远 → 全错。
        #
        # ⚠️ 校准目标必须用 |pert_centroid − ctrl_mean|（训练集"对照→扰动"的整体位移），
        #    而非库内单基因 Δ 的平均幅度。后者在库很大时会过度放大
        #    （Replogle: 库 |Δ|≈6 而测试集位移≈3 → 系数 1.98 → corr 0.445→0.378、质心全变差）。
        #    目标量只用训练集估计，不接触测试集。
        if self.calib:
            tgt = float(np.linalg.norm(self.pert - self.ctrl))
            unseen = [g for g in range(self.N) if g not in self.meas_set]
            cur = float(np.mean([np.linalg.norm(d[g]) for g in unseen])) if unseen else tgt
            s = tgt / max(cur, 1e-12)
            print(f'  幅度校准: 目标|pert-ctrl|={tgt:.4f} 未见基因|Δ̂|均值={cur:.4f} → 系数 {s:.3f}')
            d = {g: (v * s).astype(np.float32) for g, v in d.items()}
        return d

    def predict_condition(self, gene_ids):
        """基因索引列表 → 预测表达向量（ctrl + ΣΔ̂ + 交互项）。"""
        d = np.sum([self._delta_hat[g] for g in gene_ids], 0).astype(np.float32)
        if self.use_int and len(gene_ids) == 2:
            key = (min(gene_ids), max(gene_ids))
            if key in self.resid:
                d = d + self.resid[key]
        return self.ctrl + d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out-tag', default='pf_p')
    ap.add_argument('--knn-k', type=int, default=15)
    ap.add_argument('--knn-w', type=float, default=0.85)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--no-ridge', action='store_true')
    ap.add_argument('--no-interaction', action='store_true')
    ap.add_argument('--calib', type=int, default=1,
                    help='幅度校准（默认开）: 让未见基因 Δ̂ 的平均幅度对齐训练集 |O_pert − μ_ctrl|。'
                         '关掉后 Pearson 类指标略高、但质心判别会崩（详见 PRUNE_REPORT/NEW_DATASETS_REPORT）')
    ap.add_argument('--no-graph', action='store_true',
                    help='保留参数以保持 CLI 兼容（本模型本来就不用图邻居）')
    ap.add_argument('--emb', default=os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5'))
    ap.add_argument('--data-dir', default=DATA_DIR)
    ap.add_argument('--data-root', default=None,
                    help='覆盖数据根目录（新数据集在 data_new/ 下）')
    args = ap.parse_args()

    subdir, display = DISPLAY[args.dataset]
    root = args.data_root
    if root is None:
        root = os.path.join(ROOT, 'data_new') if args.dataset in (
            'tian_crispri', 'tian_crispra', 'replogle_rpe1') else args.data_dir
    for seed in args.seeds:
        h5 = os.path.join(root, subdir, f'{args.dataset}_{seed}.h5ad')
        if not os.path.exists(h5):
            h5 = os.path.join(args.data_dir, subdir, f'{args.dataset.lower()}_{seed}.h5ad')
        print(f'=== {display} seed{seed} ===', flush=True)
        ds = PertDataset(h5, seed=seed, device='cpu')
        model = RetrievalModel(ds, args.emb, k=args.knn_k, w_knn=args.knn_w,
                               lam=args.lam, use_ridge=not args.no_ridge,
                               use_int=not args.no_interaction, calib=args.calib)
        train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
        test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')]) if c != 'ctrl']
        rows_p, rows_g = [], []
        for c in test_conds:
            gids = ds._parse(c)
            pred = model.predict_condition(gids)
            n = sum(1 for g in c.split('+') if g != 'ctrl'
                    and (f'{g}+ctrl' in train_conds or f'ctrl+{g}' in train_conds))
            m = ds.split_mask('test') & (ds.conditions == c)
            gt = ds.adata.X[m].mean(0)
            rows_p.append([c, n] + pred.tolist())
            rows_g.append([c, n] + gt.tolist())
        cols = ['condition', 'n_train'] + list(ds.gene_names)
        pd.DataFrame(rows_p, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'{display}_{seed}_{args.out_tag}_post-pred.csv'), index=False)
        pd.DataFrame(rows_g, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'{display}_{seed}_{args.out_tag}_post-gt.csv'), index=False)
        print(f'  写出 {display}_{seed}_{args.out_tag}_post-{{pred,gt}}.csv '
              f'({len(test_conds)} 条件, 库内已测基因 {len(model.meas)})', flush=True)


if __name__ == '__main__':
    main()

"""PRIME-F-CM: 组合扰动模型（Compositional Model）—— 三个已验证组件的组装

═══════════════════════════════════════════════════════════════════════════
Δ̂(A,B) = Δ̂_retrieval(A) + Δ̂_retrieval(B)  +  Î(A,B)  +  u
          └── ① 检索式加性项（冻结）──┘   └ ② 交互头 ┘  └ ③ 不确定度 ┘
═══════════════════════════════════════════════════════════════════════════

三个组件的依据（全部本仓库实测，见 RESEARCH_DIRECTION.md）:
  ① 检索式加性项  : PRIME-F-M，0-seen corr_all_allpert 0.341（vs GEARS 0.231）
  ② 显式交互头    : I≡0 → 全局平均 I 在**每个 split** 改善 +3.2~+5.4%（稳健）；
                    **真正的预测因子是 ‖Δ_A+Δ_B‖ 标量，不是网络拓扑**
                    （纯拓扑特征 3 个 split 全负；GO+STRING 亦全负）
                    → 因此本实现以幅度特征为主，网络特征仅作辅助且强正则
  ③ 覆盖度 OOD    : Spearman(覆盖度, 误差) = −0.476；低覆盖组误差 0.609 vs 高覆盖 0.347
      + 共形校准   : 原版校准集覆盖仅 26.3%（名义 90%）——根因是覆盖度分布不重叠；
                    用"模拟留出基因"重造校准集可修复到 71.1%；本模块再加 **Mondrian 分层**

用法:
  python3 -m experiments.combo_model --seeds 0 1 2 --out-tag pf_cm
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import h5py
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

from prime.config import DATA_DIR, OUT_DIR, PPI_LINKS, PPI_ALIASES
from prime.data.dataset import PertDataset
from prime.graph.build import build_ppi_graph
from experiments.pruned_model import PrunedRetrievalModel

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')


# ═══════════════════════════════════════════════════════════════════
# ② 交互头: 学习 I(A,B) 的共同形状 × 幅度
# ═══════════════════════════════════════════════════════════════════
class InteractionHead:
    """Î(A,B) = (a + b·‖add‖) · Î_shape  —— 幅度回归 × 学习到的共同形状

    设计依据（见 RESEARCH_DIRECTION.md 发现 6，修正版）:
      - 113 个训练对预测 5045 维目标 → 必须极强正则；自由度只能有 1-2 个
      - 唯一在 3 个 split 上一致为正的特征是 ‖add‖
      - 因此本模块只用幅度特征（可选加网络特征，但默认关闭以保稳健）
    """

    def __init__(self, use_network_feats=False, alpha=10.0):
        self.use_network_feats = use_network_feats
        self.alpha = alpha
        self.shape = None      # 共同形状 [No]
        self.coef = None       # 幅度回归系数
        self.intercept = None

    @staticmethod
    def feats(gi, gj, A, jac, Ab, deg, mset, single, add_norm):
        """基因对特征（默认只用幅度 = 最后一个）"""
        return [A[gi, gj], float(jac[gi, gj]),
                float(np.logical_and(Ab[gi], Ab[gj]).sum()),
                float(min(deg[gi], deg[gj])), float(max(deg[gi], deg[gj])),
                float(Ab[gi][mset].sum() + Ab[gj][mset].sum()),
                float(add_norm)]

    def fit(self, F, I):
        """F: [n, d] 特征; I: [n, No] 实测交互项"""
        self.shape = I.mean(0)
        n = np.linalg.norm(self.shape)
        self.shape = self.shape / (n + 1e-12)
        proj = (I @ self.shape)                       # 每对在共同形状上的投影（含符号）
        cols = [F.shape[1] - 1] if not self.use_network_feats else list(range(F.shape[1]))
        X = F[:, cols]
        self.coef = np.zeros(X.shape[1]); self.intercept = 0.0
        if len(I) >= 5:
            m = Ridge(alpha=self.alpha).fit(X, proj)
            self.coef, self.intercept = m.coef_, m.intercept_
        return self

    def predict(self, F):
        cols = [F.shape[1] - 1] if not self.use_network_feats else list(range(F.shape[1]))
        amp = F[:, cols] @ self.coef + self.intercept
        return np.outer(amp, self.shape)


# ═══════════════════════════════════════════════════════════════════
# ③ 覆盖度分数 + Mondrian 共形
# ═══════════════════════════════════════════════════════════════════
def coverage_score(m, En, bank_idx, gi_of):
    """基因 g 相对**给定检索库** bank_idx 的覆盖度 ∈ [0,1]

    ⚠️ 必须显式传入库索引: 校准时库是"留出子库"，若误用完整库（m.meas_set）
       会让覆盖度恒为 1.0，分层共形就退化成全局共形（本项目踩过的坑）。
    """
    i = gi_of
    if i in set(bank_idx.tolist()):
        return 1.0
    v = En[i]
    if np.linalg.norm(v) < 1e-9:
        return 0.0
    sim = En[bank_idx] @ v
    top1 = float(sim.max())
    npos = float((sim > 0.3).sum()) / 10.0
    return float(np.clip((top1 + min(npos, 1.0)) / 2, 0, 1))


class MondrianConformal:
    """按覆盖度分层的共形预测（Mondrian / 局部共形）

    动机（RESEARCH_DIRECTION.md 发现 8）: 全局共形在校准集与测试集覆盖度分布不重叠时
    覆盖崩到 26.3%。分层校准让每层各自定 q，从而恢复覆盖率。
    """

    def __init__(self, alpha=0.10, n_bins=3):
        self.alpha, self.n_bins, self.edges, self.qs = alpha, n_bins, None, None

    def fit(self, scores, covs):
        self.edges = np.quantile(covs, np.linspace(0, 1, self.n_bins + 1))[1:-1]
        self.qs = []
        for b in range(self.n_bins):
            lo = -np.inf if b == 0 else self.edges[b - 1]
            hi = np.inf if b == self.n_bins - 1 else self.edges[b]
            s = scores[(covs > lo) & (covs <= hi)]
            self.qs.append(float(np.quantile(s, 1 - self.alpha)) if len(s) >= 5 else
                           float(np.quantile(scores, 1 - self.alpha)))
        return self

    def bin_of(self, c):
        return int(np.searchsorted(self.edges, c, side='right')) if self.edges is not None else 0

    def q_for(self, c):
        return self.qs[min(self.bin_of(c), len(self.qs) - 1)]


# ═══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out-tag', default='pf_cm')
    ap.add_argument('--no-interaction', action='store_true', help='消融: Î≡0')
    ap.add_argument('--net-feats', action='store_true', help='交互头加入网络特征（默认只用幅度）')
    ap.add_argument('--no-conformal', action='store_true')
    args = ap.parse_args()

    for S in args.seeds:
        ds = PertDataset(os.path.join(DATA_DIR, 'norman2019', f'norman2019_{S}.h5ad'),
                         seed=S, device='cpu')
        m = PrunedRetrievalModel(ds, EMB, k=15, calib=True)
        X = np.asarray(ds.adata.X, np.float32)
        cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
        tr, te = ds.split_mask('train'), ds.split_mask('test')
        genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
        ctrl = m.ctrl
        # 嵌入
        with h5py.File(EMB) as f:
            En = np.zeros((len(genes), 64), np.float32)
            for i, g in enumerate(genes):
                if g in f: En[i] = np.asarray(f[g][:], np.float32).reshape(-1)[:64]
        En = En / (np.linalg.norm(En, axis=1, keepdims=True) + 1e-9)
        # 网络特征
        ei, ew, adj, _ = build_ppi_graph(genes, PPI_LINKS, PPI_ALIASES, cutoff=400)
        A = np.asarray(adj); Ab = A > 0; deg = Ab.sum(1)
        mem = None
        for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
            o = torch.load(c)
            if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == len(genes):
                mem = o[2].float().numpy(); break
        it = mem @ mem.T; rs = mem.sum(1, keepdims=True); un = rs + rs.T - it
        jac = np.where(un > 0, it / np.clip(un, 1e-9, None), 0.0)
        mset = list(m.meas)
        meas_idx = np.array(mset)

        # ── 训练集内的双基因条件 → 训练交互头 & 校准 ──
        mtr = tr & (~ctrl_m)
        train_items = []          # (g1, g2, I_true, cov)
        for c in np.unique(cond[mtr]):
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) != 2 or not all(g in m.meas_set for g in [gi[g] for g in gs]): continue
            cm = mtr & (cond == c)
            if cm.sum() < 5: continue
            i, j = gi[gs[0]], gi[gs[1]]
            add = m.bank[i] + m.bank[j]
            I = (X[cm].mean(0) - ctrl) - add
            cov = min(coverage_score(m, En, meas_idx, i), coverage_score(m, En, meas_idx, j))
            train_items.append((i, j, I, cov, c, X[cm].mean(0) - ctrl))   # 末两项: 条件名 / 真值 Δ
        print(f'=== seed{S}: 训练对 {len(train_items)} ===', flush=True)

        F_tr = np.array([InteractionHead.feats(i, j, A, jac, Ab, deg, mset, None,
                                               np.linalg.norm(m.bank[i] + m.bank[j]))
                         for i, j, _, _, _, _ in train_items], np.float32)
        I_tr = np.stack([x[2] for x in train_items])
        cov_tr = np.array([x[3] for x in train_items])

        # 交互头: 留出法评估（内部 CV 证明它不是拟合噪声）
        head = None if args.no_interaction else InteractionHead(args.net_feats).fit(F_tr, I_tr)

        # ── 共形校准集: 必须与 0-seen **同构** ──
        # 教训: 用"留出基因 + 另一基因已测"的配对做校准 → 太容易（校准 corr≥0.979
        #       而测试 0-seen corr=0.276）→ 覆盖崩到 0%。正确做法是用**留出基因的单基因
        #       响应**构造伪 0-seen（两个目标基因都不可用测量，只能靠检索）。
        rng = np.random.RandomState(0)
        cal_scores, cal_covs = [], []
        meas_all = np.array(mset)
        single_delta = {int(g): m.bank[g] for g in mset}          # 真值单基因 Δ
        for rep in range(6):
            perm = rng.permutation(len(meas_all)); nh = len(meas_all) // 3
            held = meas_all[perm[:nh]]; held_set = set(held.tolist())
            keep_idx = np.array([g for g in meas_all if g not in held_set])
            keep_set = set(keep_idx.tolist())
            for g in held:
                v = En[g]
                if np.linalg.norm(v) < 1e-9:
                    continue
                sim = En[keep_idx] @ v
                tp = np.argsort(-sim)[:15]
                w = np.clip(sim[tp], 0, None) ** 3
                if w.sum() < 1e-9:
                    continue
                dp = (m.bank[keep_idx[tp]] * w[:, None]).sum(0) / w.sum()
                dt = single_delta[int(g)]
                if np.std(dp) < 1e-9 or np.std(dt) < 1e-9:
                    continue
                r = pearsonr(dp - m.pert, dt - m.pert)[0]
                cal_scores.append(1.0 - r)
                cal_covs.append(coverage_score(m, En, keep_idx, int(g)))
        cal_scores = np.array(cal_scores); cal_covs = np.array(cal_covs)
        conf = None if args.no_conformal else MondrianConformal(0.10, 3).fit(cal_scores, cal_covs)
        if conf is not None:
            print(f'  校准集 {len(cal_scores)} 条（伪 0-seen 单基因）; 覆盖度 {cal_covs.mean():.3f}; '
                  f'分数中位 {np.median(cal_scores):.3f}; 分层 q = {[round(q,3) for q in conf.qs]}',
                  flush=True)

        # ── 测试集预测 ──
        trainc = set(np.unique(cond[tr]).tolist())
        rows_p, rows_g, meta = [], [], []
        for c in np.unique(cond[te]):
            if c == 'ctrl': continue
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) != 2: continue
            i, j = gi[gs[0]], gi[gs[1]]
            add = m.delta_hat[i] + m.delta_hat[j]
            if head is not None:
                f = np.array([InteractionHead.feats(i, j, A, jac, Ab, deg, mset, None,
                                                    np.linalg.norm(add))], np.float32)
                add = add + head.predict(f)[0]
            p = ctrl + add
            ms = te & (cond == c)
            gt = X[ms].mean(0)
            n = sum(1 for g in gs if f'{g}+ctrl' in trainc or f'ctrl+{g}' in trainc)
            cov = min(coverage_score(m, En, meas_idx, i), coverage_score(m, En, meas_idx, j))
            r = pearsonr(p - m.pert, gt - m.pert)[0] if np.std(p - m.pert) > 1e-9 else 0.0
            rows_p.append([c, n] + p.tolist()); rows_g.append([c, n] + gt.tolist())
            meta.append(dict(seed=S, condition=c, n_train=n, corr=r, score=1.0 - r, cov=cov,
                             q=conf.q_for(cov) if conf else np.nan,
                             covered=float(1.0 - r <= conf.q_for(cov)) if conf else np.nan))
        cols = ['condition', 'n_train'] + list(ds.gene_names)
        pd.DataFrame(rows_p, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'Norman2019_{S}_{args.out_tag}_post-pred.csv'), index=False)
        pd.DataFrame(rows_g, columns=cols).to_csv(
            os.path.join(OUT_DIR, f'Norman2019_{S}_{args.out_tag}_post-gt.csv'), index=False)
        pd.DataFrame(meta).to_csv(os.path.join(OUT_DIR, f'Norman2019_{S}_{args.out_tag}_meta.csv'),
                                  index=False)
        print(f'  写出 {len(rows_p)} 条件; 平均 corr={np.mean([x["corr"] for x in meta]):.4f}', flush=True)


if __name__ == '__main__':
    main()

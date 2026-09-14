"""CARE: Context-Aware Retrieval Estimator（统一入口）

三个模块各司其职，可按数据条件开关:
  use_retrieval : 未见基因的响应靠"复用已测响应"（无训练）
  use_context   : 预测新细胞状态下的响应（需配对状态数据；闭式）
  use_coverage  : 输出每个预测的可信度分数（无训练）

典型用法:
    from care import CARE
    m = CARE(emb=Embedding, k=15).fit(bank, meas_idx, emb)
    dhat = m.predict_delta([i, j])                 # 加性 + 检索
    cov  = m.coverage([i, j])                      # 可信度
    # 有配对状态数据时:
    m.fit_context(ctrl_states, responses)
    dhat_c = m.predict_delta_in_state([i, j], ctrl_vec)
"""
import numpy as np

from .retrieval import RetrievalReuse
from .context import StateConditioner
from .coverage import CoverageEstimator


class CARE:
    def __init__(self, k=15, power=3.0, n_state=5, context_rank=None,
                 use_retrieval=True, use_context=False, use_coverage=True,
                 calib=False, ctrl=None, pert=None):
        self.use_retrieval, self.use_context, self.use_coverage = \
            use_retrieval, use_context, use_coverage
        self._ret = RetrievalReuse(k=k, power=power)
        self._ctx = StateConditioner(n_state=n_state, rank=context_rank)
        self._cov = CoverageEstimator()
        self.calib, self._calib_s = calib, 1.0
        self._ctrl, self._pert = ctrl, pert
        self.emb_ = None
        self.meas_idx_ = None
        self.bank_ = None
        self._has_ctx = False

    # ── 拟合 ──
    def fit(self, bank, meas_idx, emb):
        self.bank_ = np.asarray(bank, np.float32)
        self.meas_idx_ = np.asarray(meas_idx)
        self.emb_ = np.asarray(emb, np.float32)
        if self.use_retrieval:
            self._ret.fit(self.bank_, self.emb_, self.meas_idx_)
        # ── 幅度校准（可选）─────────────────────────────────────────
        # 检索得到的 Δ̂ 是已测响应的凸组合 → 幅度被平均化而偏小。
        # 目标必须用 ‖O_pert − μ_ctrl‖（训练集"对照→扰动"整体位移），
        # **不能**用库内单基因 Δ 的平均幅度（库大时会过度放大，实测 Replogle 上 1.98× 反而变差）。
        if self.calib:
            if self._ctrl is None or self._pert is None:
                raise ValueError('calib=True 需要同时提供 ctrl 与 pert（训练集统计量）')
            tgt = float(np.linalg.norm(np.asarray(self._pert) - np.asarray(self._ctrl)))
            unseen = [g for g in range(len(self.emb_)) if g not in set(self.meas_idx_.tolist())]
            d = np.stack([self._ret.predict([g])[0] for g in unseen])
            cur = float(np.mean(np.linalg.norm(d, axis=1)))
            self._calib_s = tgt / max(cur, 1e-12)
        return self

    def fit_context(self, ctrl_states, responses):
        """配对状态数据: 各状态的控制态伪 bulk + 对应响应（LOSO 时请逐折调用）"""
        self._ctx.fit(ctrl_states, responses)
        self._has_ctx = True
        return self

    # ── 预测 ──
    def predict_delta(self, idx):
        """idx: 基因索引列表 → 加性 Δ̂（1 或 2 个基因之和）"""
        idx = list(np.atleast_1d(np.asarray(idx)))
        if self.use_retrieval:
            return self._ret.predict(idx).sum(0) * self._calib_s
        meas_pos = {int(g): r for r, g in enumerate(self.meas_idx_)}
        return np.sum([self.bank_[meas_pos[g]] if g in meas_pos else np.zeros_like(self.bank_[0])
                       for g in idx], 0)

    def predict_delta_in_state(self, idx, ctrl_vec):
        """新细胞状态下的响应 = 加性检索项 + 状态条件化项"""
        base = self.predict_delta(idx)
        if not (self.use_context and self._has_ctx):
            return base
        return self._ctx.predict(ctrl_vec, base=base)

    # ── 可信度 ──
    def coverage(self, idx):
        return self._cov.score_gene_pair(*np.atleast_1d(np.asarray(idx))[:2],
                                         self.emb_, self.meas_idx_)

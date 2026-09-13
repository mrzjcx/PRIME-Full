"""① 检索式响应复用（无训练）

Δ̂_g = Σ_j ω_j · Δ_j / Σ ω_j ,  ω_j = max(cos(z_g, z_j), 0)^3
z = STRING node2vec 嵌入（外部先验）；Δ_j = 训练集实测单基因响应

依据: RESEARCH_DIRECTION.md 发现 2/6/9 —— 网络拓扑特征预测不了交互方向，
但"复用已测响应"本身在 0-seen 上稳定优于 GEARS 与加性基线。
"""
import numpy as np


class RetrievalReuse:
    def __init__(self, k=15, power=3.0):
        self.k, self.power = k, power
        self.bank_ = None      # [n_meas, n_out]
        self.emb_ = None       # [n_genes, d] 单位向量
        self.meas_idx_ = None
        self._fixed = None

    def fit(self, bank, emb, meas_idx):
        """bank: 已测基因的实测响应; emb: 全体基因嵌入; meas_idx: 库内基因索引"""
        self.bank_ = np.asarray(bank, np.float32)
        e = np.asarray(emb, np.float32)
        self.emb_ = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        self.meas_idx_ = np.asarray(meas_idx)
        self._fixed = None
        return self

    def predict(self, idx):
        """idx: [n] 待预测基因索引 → Δ̂ [n, n_out]"""
        idx = np.atleast_1d(np.asarray(idx))
        out = np.zeros((len(idx), self.bank_.shape[1]), np.float32)
        mset = set(self.meas_idx_.tolist())
        gmean = self.bank_.mean(0)
        for r, g in enumerate(idx):
            if g in mset:
                out[r] = self.bank_[list(self.meas_idx_).index(g)] if False else \
                    self.bank_[np.where(self.meas_idx_ == g)[0][0]]
                continue
            v = self.emb_[g]
            if np.linalg.norm(v) < 1e-9:
                out[r] = gmean; continue
            sim = self.emb_[self.meas_idx_] @ v
            top = np.argsort(-sim)[:self.k]
            w = np.clip(sim[top], 0, None) ** self.power
            out[r] = (self.bank_[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
        return out

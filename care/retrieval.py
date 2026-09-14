"""① 检索式响应复用（无训练）

Δ̂_g = Σ_j ω_j · Δ_j / Σ ω_j ,  ω_j = max(cos(z_g, z_j), 0)^3
z = STRING node2vec 嵌入（外部先验）；Δ_j = 训练集实测单基因响应

依据: RESEARCH_DIRECTION.md 发现 2/6/9 —— 网络拓扑特征预测不了交互方向，
但"复用已测响应"本身在 0-seen 上稳定优于 GEARS 与加性基线。

⚠️ 后续审计的重要限定（见 CARE_COMPARISON.md §5.1）: 在未见单基因条件上，
   真实邻居检索 corr=0.5391 vs 随机邻居 0.4462（p=5.3e-07 ***）
   vs **全局平均兜底 0.5485（p=0.71 n.s.）**。
   即检索显著优于随机，但与"直接输出全局平均 Δ̄"无统计差别 ——
   嵌入检索带来的"个体化方向"几乎不携带超出共同响应程序的信息。
   因此**不可**把 0-seen 表现归因于"检索找到了合适的生物学邻居"。
"""
import numpy as np


class RetrievalReuse:
    def __init__(self, k=15, power=3.0, zscore=True):
        """zscore: 先对嵌入做按维 z-score 再归一化（= pruned_model 的口径）。
        关闭时直接对原始嵌入归一化；两者邻域不同，会改变预测（非等价实现）。"""
        self.k, self.power, self.zscore = k, power, zscore
        self.bank_ = None      # [n_meas, n_out]
        self.emb_ = None       # [n_genes, d] 单位向量
        self.meas_idx_ = None
        self._fixed = None

    def fit(self, bank, emb, meas_idx):
        """bank: 已测基因的实测响应; emb: 全体基因嵌入; meas_idx: 库内基因索引

        bank 允许两种形式（自动识别，避免调用方传错导致静默退化）:
          · 紧凑 [|meas_idx|, n_out]         —— 推荐
          · 全尺寸 [n_gene, n_out]（绝大多数行为 0）—— 自动按 meas_idx 抽取
        """
        bank = np.asarray(bank, np.float32)
        meas_idx = np.asarray(meas_idx)
        if bank.shape[0] == np.asarray(emb).shape[0] != len(meas_idx):
            bank = bank[meas_idx]              # 全尺寸 → 抽取已测行
        self.bank_ = bank
        e = np.asarray(emb, np.float32)
        # 无嵌入的基因必须在 z-score **之前**标记：全零行 z-score 后会变成
        # (0-mean)/std ≈ 1e-6 的非零向量，从而绕过"无嵌入→全局平均"的兜底分支。
        self.no_emb_ = np.linalg.norm(e, axis=1) < 1e-9
        if self.zscore:                        # 与 pruned_model 一致：按维 z-score
            e = (e - e.mean(0, keepdims=True)) / (e.std(0, keepdims=True) + 1e-6)
            e[self.no_emb_] = 0.0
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

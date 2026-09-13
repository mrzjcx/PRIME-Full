"""③ 覆盖度可信度（无训练）

cov(g) ∈ [0,1] = (top-1 余弦 + min(正邻居数/10, 1)) / 2   —— 相对**给定检索库**
  · 库内基因 → 1.0
  · 无嵌入 → 0.0

依据: RESEARCH_DIRECTION.md 发现 9 —— 按 cov 四分位分层，误差 0.562 → 0.175（3.21×），
Spearman(cov, error) = −0.517；且**共形覆盖率保证在组合 shift 下不可得**（发现 8），
故本模块只输出"可信度分数"，不声称覆盖率。
"""
import numpy as np


class CoverageEstimator:
    def __init__(self, pos_thresh=0.3, pos_scale=10.0):
        self.pos_thresh, self.pos_scale = pos_thresh, pos_scale

    @staticmethod
    def _prep(emb):
        e = np.asarray(emb, np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

    def score(self, idx, emb, bank_idx):
        """返回每个基因相对 bank_idx 的覆盖度；条件级取两基因的 min"""
        En = self._prep(emb); bank_idx = np.asarray(bank_idx)
        bset = set(bank_idx.tolist())
        out = []
        for g in np.atleast_1d(np.asarray(idx)):
            g = int(g)
            if g in bset:
                out.append(1.0); continue
            v = En[g]
            if np.linalg.norm(v) < 1e-9:
                out.append(0.0); continue
            sim = En[bank_idx] @ v
            top1 = float(sim.max())
            npos = min(float((sim > self.pos_thresh).sum()) / self.pos_scale, 1.0)
            out.append(float(np.clip((top1 + npos) / 2, 0, 1)))
        return np.array(out)

    def score_gene_pair(self, i, j, emb, bank_idx):
        return float(self.score([i, j], emb, bank_idx).min())

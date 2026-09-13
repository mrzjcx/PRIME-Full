"""② 连续状态条件化（闭式，少参数）

核心: 把"响应"分解到低秩基上，基系数由**连续细胞状态坐标**决定
    Δ(P, c) ≈ Σ_k a_k(z_c) · B_k ,   a(z_c) = Ridge(z_c)
  z_c = 控制态表达的低维投影（默认前 k 个 PC）

依据: RESEARCH_DIRECTION.md 发现 13 —— Kang 配对设计上 LOSO 泛化 0.865 → 0.916
（+0.051, p=0.005），且**离散 one-hot 完全无效（+0.000）** → 必须连续。
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler


class StateConditioner:
    def __init__(self, n_state=5, rank=None, alphas=None):
        self.n_state, self.rank = n_state, rank
        # ⚠️ 状态数很少（Kang 只有 10 种），必须允许很弱的正则，否则 RidgeCV 会选到
        #    网格上界而严重欠拟合（实测 alpha 上界 1e4 时 R²≈0.01）。故把下界放到 1e-4。
        self.alphas = np.logspace(-4, 3, 30) if alphas is None else alphas
        self._pca = self._sc = self._ridge = None
        self.basis_ = self.mean_resp_ = None

    def fit(self, ctrl_states, responses):
        """ctrl_states: [C, n_gene] 各状态的控制态伪 bulk; responses: [C, n_out] 对应响应"""
        X = np.asarray(ctrl_states, np.float32); Y = np.asarray(responses, np.float32)
        self._sc = StandardScaler().fit(X)
        n_pc = min(self.n_state, X.shape[0] - 1, X.shape[1])
        self._pca = PCA(n_components=n_pc).fit(self._sc.transform(X))
        Z = self._pca.transform(self._sc.transform(X))
        r = self.rank or min(Z.shape[1], Y.shape[0] - 1)
        # 低秩基 = 响应的前 r 个主方向
        self.mean_resp_ = Y.mean(0)
        Yc = Y - self.mean_resp_
        U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
        self.basis_ = Vt[:r]                                   # [r, n_out]
        A = Yc @ self.basis_.T                                 # [C, r] 基系数
        # ⚠️ 样本数 = 状态数（极少，如 Kang 只有 10）。
        #    RidgeCV(cv=LeaveOneOut) 在单样本上 R² 未定义 → 全 NaN → `alpha_` 变成上界并严重欠拟合
        #    （实测 R²≈0.01）。故按样本量选择策略:
        #      ≥8 个状态 → 用 5 折 CV 的 RidgeCV；否则用 GCV（闭式、不需要留出集）。
        n = Z.shape[0]
        if n >= 8:
            self._ridge = RidgeCV(alphas=self.alphas, cv=min(5, n)).fit(Z, A)
        else:
            self._ridge = RidgeCV(alphas=self.alphas, gcv_mode='svd').fit(Z, A) \
                if hasattr(RidgeCV(), 'gcv_mode') else Ridge(alpha=1e-2).fit(Z, A)
        return self

    def transform_state(self, ctrl_vec):
        return self._pca.transform(self._sc.transform(np.atleast_2d(ctrl_vec)))

    def predict(self, ctrl_vec, base=None):
        """给定新状态的控制态表达 → 该状态的响应（可叠加 base 作为加性先验）"""
        z = self.transform_state(ctrl_vec)
        A = np.atleast_2d(self._ridge.predict(z))
        out = self.mean_resp_ + (A @ self.basis_)[0]
        return out if base is None else np.asarray(base, np.float32) + out

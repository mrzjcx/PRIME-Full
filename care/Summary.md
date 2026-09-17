# CARE 详解（Summary）

> 版本：`care/` @ 分支 `feat/prime-f1`
> 本文比 `care/README.md` 更详细：**逐行贴出实现代码**，给出每个函数的输入/输出契约、
> 实测依据的**来源标注**（本会话实测 / 仓库既有文档），并逐条列出局限与意义。
>
> **数字来源约定**（严格区分，避免混淆）：
> - 🟢 **[本会话实测]** = 我在 2026-09-15/16 用本仓库脚本跑出来的数字，脚本文件在括号内给出
> - 🔵 **[仓库文档]** = 仓库里既有的记录（`README.md`、`pruned_model.py` docstring、
>   `CARE_COMPARISON.md` 等），我**引用**但未在本会话重跑
> - 凡是两者都没有的，我一律写"未验证"

---

## 0. 一句话定位

CARE（Context-Aware Retrieval Estimator）是一个**无神经网络、无梯度训练**的扰动响应预测器：
三个模块全部由「查表 / 闭式最小二乘 / 加权平均」构成，参数量远小于任何深度模型
（`prime_f1.py` 是 79,062 个可训练参数；CARE 是 **0 个**可训练参数 + 一个闭式 Ridge）。

它的价值不在"刷分"，而在两点：

1. **它是一个诚实的强基线**——把"零知识/零训练能做到什么"钉死；
2. **它是一个混杂因素的显式对照**——当深度模型的增益无法超过它时，说明该增益来自
   共同响应程序（CRP）而非扰动特异信息。

---

## 1. 数学模型

```
Δ̂(P, c) = ① Σ_{g∈P} Σ_j ω_j Δ_j / Σ_j ω_j        ← 检索式响应复用（无训练）
           + ② Σ_k a_k(z_c) · B_k                  ← 连续状态条件化（闭式 Ridge）
           （× 可选全局幅度校准 s）

其中：
  P        = 扰动条件（1 或 2 个基因；如 FOXF1+HOXL2）
  c        = 细胞状态（用控制态表达向量表示）
  z        = 基因的外部嵌入（STRING node2vec，64 维）
  z_c      = 控制态表达的前若干个主成分
  Δ_j      = 训练集实测的单基因响应（"响应库"里的第 j 条）
  ω_j      = max(cos(z_g, z_j), 0)^3                ← cos³ 权重
  B_k      = 响应的低秩基（SVD 得到的前 r 个方向）
  a_k(z_c) = Ridge(z_c → 基系数)

cov(g) = ½ [ max_j cos(z_g, z_j) + min(#邻居(cos>0.3)/10, 1) ]   ← ③ 覆盖度可信度
```

**关键点**：模块 ① 的输出是"**已测响应的凸组合**"（权重全正、和为 1），
因此它**永远不会产生训练集里没出现过的响应方向**。这是 CARE 全部优势与全部局限的根源。

---

## 2. 逐模块详解

### ① `care/retrieval.py` — 检索式响应复用（无训练，0 参数）

**完整代码**：

```python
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
                out[r] = self.bank_[np.where(self.meas_idx_ == g)[0][0]]
                continue
            v = self.emb_[g]
            if np.linalg.norm(v) < 1e-9:
                out[r] = gmean; continue
            sim = self.emb_[self.meas_idx_] @ v
            top = np.argsort(-sim)[:self.k]
            w = np.clip(sim[top], 0, None) ** self.power
            out[r] = (self.bank_[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
        return out
```

**输入 / 输出契约**：

| 项 | 形状 / 类型 | 含义 |
|---|---|---|
| `fit(bank, emb, meas_idx)` 入参 | `bank` `[n_meas, n_out]` float32（或全尺寸 `[n_gene, n_out]`） | 训练集**实测单基因响应**；`n_out` = 输出基因数（Norman 为 5045） |
| | `emb` `[n_gene, d]` float32 | 外部基因嵌入（STRING node2vec，d=64） |
| | `meas_idx` `[n_meas]` int | 库内基因在 `emb` 行轴上的索引 |
| `predict(idx)` 入参 | `idx` `[n]` int | 待预测基因索引（1 或 2 个） |
| `predict` 返回 | `[n, n_out]` float32 | **每个基因**的 Δ̂；条件级预测 = 各行求和 |
| 内部状态 | `bank_`、`emb_`、`meas_idx_`、`no_emb_` | 无任何可训练参数 |

**三条设计细节及其理由**（都写在代码注释里，来自实际踩坑）：

1. **`no_emb_` 必须在 z-score 之前判定**。全零行做完 z-score 会变成
   `(0-mean)/std` 的**非零**向量，从而绕过"无嵌入 → 全局平均"的兜底分支，
   拿一个噪声向量去做 kNN。（`pruned_model.py` 的注释记录了同样的坑，涉及 2703 个基因。）
2. **`zscore` 开关**：`pruned_model` 先按维 z-score 再归一化，而早期 `RetrievalReuse`
   直接归一化原嵌入 —— 两者余弦邻域不同，**不是等价实现**。默认 `True` 与其对齐。
3. **已测基因直接查表**（`if g in mset`）：保证 CARE 在已测基因上**严格等于**响应库，
   这是它"嵌套于 additive 基线"的结构性保证。

**实测依据** 🔵 **[仓库文档，`care/retrieval.py` docstring + `CARE_COMPARISON.md` §5.1]**：
在 41 个未见单基因测试条件上，真实邻居检索 `corr=0.5391`、随机邻居 `0.4462`（p=5.3e-07）、
**全局平均兜底 `0.5485`（p=0.71，与真实检索无显著差别）**。
→ **不可**把 0-seen 表现归因于"检索找到了合适的生物学邻居"。

🟢 **[本会话实测，`analysis/step0_module_tests.py` M3]** 独立复现了同一结论：
68 个已测基因做留一，cos³ 核 `corr = 0.4291 / 0.4340 / 0.4817`（seed 0/1/2）
vs 全局均值 `0.4567 / 0.4275 / 0.4787`，配对 Wilcoxon
`p = 0.1869 / 0.8931 / …` —— **与全局均值无显著差别**。

---

### ② `care/context.py` — 连续状态条件化（闭式 Ridge）

**完整代码**：

```python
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
```

**输入 / 输出契约**：

| 项 | 形状 | 含义 |
|---|---|---|
| `fit(ctrl_states, responses)` | `[C, n_gene]`、`[C, n_out]` | **C 个细胞状态**各自的对照态伪 bulk 与对应响应 |
| `predict(ctrl_vec, base=None)` | `ctrl_vec` `[n_gene]` → 返回 `[n_out]` | 新状态下的响应；`base` 可叠加模块 ① 的加性预测 |
| 参数 | `PCA(5) + StandardScaler + Ridge(r×5)` + 基 `[r, n_out]` | 全部**闭式**，无梯度 |

**为什么必须是"连续"状态**：🔵 **[仓库文档，`context.py` docstring + `README.md`]**：
Kang 配对设计上 LOSO 泛化 `0.865 → 0.916（+0.051, p=0.005）`，
而**离散 one-hot 编码增益为 `+0.000`**（LOSO 下对新状态 one-hot 恒为 0）——
所以状态必须用连续坐标（控制态表达的前几个 PC）表示。

**两个已被实测修正的超参陷阱**（都在注释里留档）：
1. `alphas` 网格上界太大（1e4）→ RidgeCV 选到上界 → 严重欠拟合（R²≈0.01），故下界放到 1e-4；
2. `RidgeCV(cv=LeaveOneOut)` 在"样本数 = 状态数 = 10"时 R² 未定义 → 全 NaN →
   `alpha_` 变上界。故按样本量切换：≥8 状态用 5 折 CV，否则用 GCV。

---

### ③ `care/coverage.py` — 覆盖度可信度（无训练，0 参数）

**完整代码**：

```python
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
```

**输入 / 输出**：`score(idx, emb, bank_idx)` → `[n]` ∈ [0,1] 的分数；`score_gene_pair` → 标量（两基因取 min）。
**输出语义**：不是"预测误差"，而是"**该基因在给定检索库中的邻域质量**"。
库内基因 = 1.0，无嵌入 = 0.0。

🔵 **[仓库文档，`coverage.py` docstring]**：按 cov 四分位分层，误差 `0.562 → 0.175`（**3.21×**），
`Spearman(cov, error) = −0.517`。

---

### ④ `care/model.py` — 统一入口

**完整代码**（关键部分）：

```python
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
        self.emb_ = None; self.meas_idx_ = None; self.bank_ = None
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
```

**幅度校准的关键设计**（注释已写明）：
目标是 `‖O_pert − μ_ctrl‖`（训练集"对照 → 扰动"的整体位移），**不是**库内单基因 Δ 的平均幅度——
后者在库大时会过度放大（🔵 **[仓库文档]**：Replogle 上实测 1.98× 反而变差）。

---

## 3. 端到端输入 / 输出（一张图）

```
输入（全部 train-only）
├─ bank          [68, 5045]  训练集实测单基因响应（Norman seed0 为 68 个基因）
├─ emb           [5045, 64]  STRING node2vec（覆盖率约 51%，2583/5045）
├─ meas_idx      [68]        库内基因索引
├─ ctrl / pert   [5045]      训练集对照均值 / 扰动质心（仅幅度校准用）
└─ (可选) ctrl_states [C,5045] + responses [C,5045]   配对状态数据

输出
├─ predict_delta([i, j])      [5045]   Δ̂（ctrl 参考），条件预测 = μ_ctrl + Δ̂
├─ predict_delta_in_state(..) [5045]   Δ̂ + 状态项
└─ coverage([i, j])           float    ∈ [0,1] 可信度

参数量：0（可训练）+ 闭式 Ridge 的 [r × 5] 系数矩阵
最重运算：一次 [68, 64] × [64] 的余弦计算 + 一次 5045 维加权平均
```

---

## 4. 与 additive 这类方法的对比（本会话实测）

### 4.1 结构上的关系

| | additive | CARE (pf_m) |
|---|---|---|
| 条件预测 | `Δ̂ = Σ_{g∈P} δ_g` | `Δ̂ = Σ_{g∈P} δ̂_g`（**同一加性结构**） |
| 已测基因 `δ_g` | 直接查表 `bank[g]` | 直接查表 `bank[g]`（**完全相同**） |
| **未见基因 `δ̂_g`** | 兜底 = 全局均值 Δ̄（或 CRP） | **kNN 检索**：嵌入空间 cos³ 加权平均 + 幅度校准 |
| 交互项 | 无 | 无 |
| 训练 | 无 | 无 |
| 参数量 | 0 | 0 |

**一句话**：`CARE = additive + （把"未见基因兜底"从全局均值换成 kNN 检索）+ 幅度校准`。
**两者只在"条件里含未见基因"时才有区别**——这正是分层结果的分水岭。

### 4.2 分层实测 🟢 **[本会话实测，`analysis/step0_module_tests.py` M1，Norman seed0，P1 划分]**

`corr_all_allpert`（Systema 核心指标，O_pert 参考）：

| 分层 | n | **CRP** | **additive** | **CARE (retrieval)** | CARE − additive |
|---|---|---|---|---|---|
| 2-gene all | 76 | 0.0002 | 0.5492 | **0.5947** | +0.0455 |
| **0-seen** | 16 | −0.0197 | 0.1690 | **0.2659** | **+0.0969** |
| 1-seen | 47 | 0.0041 | 0.5941 | **0.6349** | +0.0408 |
| 2-seen | 13 | 0.0106 | **0.8550** | 0.8539 | −0.0011 |
| **1-gene** | 41 | 0.0111 | 0.0111 | **0.2796** | **+0.2685** |

同一批数据的传统指标 `corr_all`（ctrl 参考）：

| 分层 | CRP | additive | CARE |
|---|---|---|---|
| 2-gene all | 0.5572 | 0.7289 | 0.7373 |
| 0-seen | 0.5276 | 0.5276 | 0.5294 |
| 2-seen | 0.5914 | 0.9112 | 0.9112 |
| 1-gene | 0.5093 | 0.5093 | 0.5391 |

**三条可直接引用的结论**：

1. **在 ctrl 参考指标上，CRP（零参数、只输出训练集平均响应）就能拿 0.51–0.64**；
   而在 O_pert 参考的 `corr_all_allpert` 上 CRP ≈ 0 —— **Systema 的核心指标在设计上已剥离 CRP**，
   真正被 CRP 抬高的是传统 `corr_all`。🟢 **[本会话实测]**
2. **CARE 相对 additive 的增益高度集中在"有未见基因"的场景**：1-gene **+0.2685**、
   0-seen **+0.0969**；而在 2-seen（两基因都已测）**≈0（−0.0011）**——因为此时两者完全等价。
3. **CARE 相对"全局均值兜底"没有优势**（见 §2① 的两条独立实测）：
   即 0-seen 上的提升**不能**归因于"检索找到了生物学邻居"。

### 4.3 与深度模型的对比 🟢 **[本会话实测，`analysis/unified_table.py`，P1 划分 3 seeds 合并]**

`corr_all_allpert`，2-seen 分层（n=43）：

| 方法 | corr_all_allpert | PDS | R²_w(Δ) | L2 | MSE | centroid_rank |
|---|---|---|---|---|---|---|
| PRIME-F1 | 0.8658 | 0.9881 | **0.8137** | **2.8326** | **0.0019** | 0.0292 |
| CARE+ (pf_cm) | **0.8686** | **0.9908** | 0.8041 | 2.9229 | 0.0019 | 0.0280 |
| **CARE (pf_m)** | 0.8657 | 0.9887 | 0.7624 | 3.1080 | 0.0023 | 0.0453 |
| **additive（零参数）** | 0.8658 | 0.9881 | 0.8137 | 2.8326 | 0.0019 | 0.0292 |
| GEARS | 0.5446 | 0.9044 | 0.5636 | 4.5648 | 0.0044 | 0.1634 |
| scBIG（ICML 2026，跨基因轴迁移） | 0.0195 | 0.4783 | −16.42 | 39.25 | 0.3054 | 1.0086 |

> ⚠️ **2-seen 上 additive 与 PRIME-F1 完全同分（0.8658 / 0.8137 / 2.8326）** ——
> 这就是"2-seen 场景下指标虚高"的直接证据：**一个零参数基线就能追平深度模型**。
> CARE 在此略低于二者，因为它把幅度校准作用到了不该作用的地方（2-seen 无未见基因）。

---

## 5. CARE 的适用边界（7 数据集实测）

🟢 **[本会话实测，`analysis/care_boundary.py`]**
指标：`corr_all_allpert`；`Δ = CARE − 基线`，配对 Wilcoxon：

| 数据集 | n | **CARE** | additive | **global-mean** | Δ vs additive | p | 判定 |
|---|---|---|---|---|---|---|---|
| Adamson2016 | 21×3 | **0.4423** | 0.0031 | 0.0018 | +0.4392 | 0.0013 | ✅ 强 |
| ReplogleK562 | 272 | **0.4524** | 0.0019 | 0.0017 | +0.4505 | 3e−43 | ✅ 强 |
| ReplogleRPE1 | 526×3 | **0.3371** | −0.0024 | 0.0468 | +0.3394 | 6e−53 | ✅ 强 |
| Norman2019 | 114×3 | **0.4899** | 0.3733 | −0.0144 | +0.1165 | 1e−4 | ✅ 有效 |
| **DixitCombo** | 33 | 0.1280 | −0.0176 | **0.2117** | +0.1456 | 3e−7 | ⚠️ **输给全局均值 −0.0837** |
| TianCRISPRa | 25×3 | 0.0773 | −0.0009 | −0.0007 | +0.0782 | **0.25 n.s.** | ⚠️ 不显著 |
| **TianCRISPRi** | 46×3 | **0.0063** | −0.0092 | −0.0094 | +0.0155 | **0.38 n.s.** | ❌ **基本失效（≈0）** |

**边界判据（跨数据集相关，n=7）** 🟢 **[本会话实测]**：

| 数据集属性 | 与 CARE 增益的相关 | p |
|---|---|---|
| **平均效应强度 `mean_effect`** | **r = +0.780** | **0.038** |
| 单基因场景效应强度 | **r = +0.794** | **0.033** |
| 响应库大小 `n_bank` | r = +0.509 | 0.244 |
| 测试条件数 `n_test` | r = +0.473 | 0.283 |

**机理**：检索的前提是"**有信息可复用**"。当数据集本身扰动效应弱（信噪比低）时，
已测响应之间没有稳定可迁移的结构，复用同样没有信息——这与 §2① 的
"检索 ≈ 全局均值"是同一枚硬币的两面。

---

## 6. 局限（逐条附实测依据）

| # | 局限 | 实测依据 |
|---|---|---|
| 1 | **不建模交互**：条件预测是纯加性的 | 🔵 **[仓库文档，`pruned_model.py`]**：组合交互项实测命中 **0/76** 条测试条件（测试组合与训练组合按 split 定义不相交）；`--no-interaction` 与默认输出 `max|Δ|=0.000000` |
| 2 | **检索在未见基因上不优于"直接输出全局平均"** | 🔵 **[仓库文档]**：真实邻居 0.5391 / 随机邻居 0.4462（p=5.3e−07）/ 全局平均 **0.5485（p=0.71）**；🟢 **[本会话实测]** 独立复现：cos³ 0.4291/0.4340/0.4817 vs 全局均值 0.4567/0.4275/0.4787，p=0.19/0.89 |
| 3 | **依赖两个外部先验且覆盖率有限** | 🟢 **[本会话实测打印]**：STRING 嵌入命中 **2583/5045 ≈ 51%**；响应库 **68/5045 ≈ 1.3%**（Norman seed0，P1 划分） |
| 4 | **幅度校准只是一个全局标量** | 代码 `self._calib_s` 为单个 float；🔵 **[仓库文档]**：系数在不同数据集上从约 0.70 到 1.11 变化 |
| 5 | **弱效应数据集上失效** | 🟢 **[本会话实测]**：TianCRISPRi CARE 0.0063（p=0.38 n.s.）；TianCRISPRa 0.0773（p=0.25 n.s.） |
| 6 | **可能输给零参数基线** | 🟢 **[本会话实测]**：DixitCombo 上 CARE 0.1280 < global-mean 0.2117（差 −0.0837） |
| 7 | **状态条件化需要配对设计且信噪比足够** | 🔵 **[仓库文档]**：收益随状态效应信噪比 R 上升（r=+0.92）；SciPlex2 有配对结构但 R 不足 → 无增益 |
| 8 | **Ridge 描述符回退实际未生效** | 🔵 **[仓库文档，`pruned_model.py`]**：w_knn=0.85 时 kNN 占 85%，且 Ridge 预测本身 ≈ 全局均值；去掉后 Norman 0.5983→0.6071（更好） |
| 9 | **共形覆盖率保证结构性不可得** | 🔵 **[仓库文档]**：0-seen 实测覆盖率 **0%**（名义 90%）；2-seen 97.7%，根因是校准集与测试集覆盖度分布不重叠 |

---

## 7. 意义（为什么这个"弱方法"值得作为基准）

1. **它把"零训练能做到什么"钉死成一个数字。** 任何深度模型若不能显著超过 CARE，
   其增益就无法与"共同响应程序"区分开。🟢 **[本会话实测]** 在 P1 的 2-seen 上，
   **additive（零参数）与 PRIME-F1 完全同分** —— 这正是需要 CARE 这类基准的原因。

2. **它是"是否存在扰动特异信息"的显式对照。** 🟢 **[本会话实测]** CARE 相对 additive 的增益
   在 1-gene 上 +0.2685、0-seen 上 +0.0969，而在 2-seen 上 ≈0 —— 增益出现的位置
   精确对应"条件里含未见基因"，说明它确实在做"把已测响应迁移给未测基因"这件事，
   而**不是**在拟合共同响应程序。

3. **它的失败模式是可解释的、可预测的。** 🟢 **[本会话实测]** 跨 7 个数据集，
   CARE 的增益与数据集平均效应强度相关 r=+0.780（p=0.038），而与其库大小无关（p=0.244）。
   这给"什么时候不该用检索类方法"提供了一个**可操作的判据**。

4. **它自带一个免费的可信度分数**（模块 ③），分层误差 3.21×，
   可作为"这条预测该不该信"的提示——深度模型通常没有这个输出。

5. **它是完全确定性的**：无随机初始化、无梯度、CPU 秒级可复现，
   因此**任何数值差异都可归因于数据或口径，而不是训练噪声**——这对排查
   "指标口径陷阱"极有价值（本会话正是靠这类确定性基线才发现了多处口径问题）。

---

## 8. 复现命令

```bash
cd /workspace/code-dsh/PRIME-full

# 单元/集成测试（12 项，含 Kang 集成测试）
python3 care/test_care.py

# 本会话用于产出本文数字的脚本
python3 -u analysis/step0_module_tests.py --seeds 0 1 2      # M1 分层表 + M3 留一
python3 -u analysis/step0e_strict_loo.py  --seeds 0 1 2      # 严格留一（cos³ vs 全局均值）
python3 -u analysis/care_boundary.py                          # 7 数据集边界 + 判据相关
python3 -u analysis/unified_table.py --protocol p1 --seeds 0 1 2 \
    --methods primef1 pf_m additive gears --out results/unified_p1.csv
```

---

## 9. 诚实清单：本文未验证 / 存疑的部分

| 项 | 状态 |
|---|---|
| Kang 状态条件化 `+0.051, p=0.005` 与 `离散 one-hot +0.000` | 🔵 **[仓库文档]**，我**未在本会话重跑**（`experiments/kang_care_eval.py`、`care/test_care.py` 里可复现） |
| 覆盖度分层 `3.21×`、`Spearman −0.517` | 🔵 **[仓库文档]**，未在本会话重跑 |
| 交互项命中 `0/76`、`max|Δ|=0.000000` | 🔵 **[仓库文档，`pruned_model.py` docstring]**，未在本会话重跑 |
| 幅度校准系数 `0.70~1.11` 的跨数据集变化 | 🔵 **[仓库文档]**，未在本会话重跑 |
| `care_boundary.py` 中 Adamson/Replogle 的 `additive ≈ 0` | 这些数据集的测试条件**全是未见单基因** → additive 退化为 CRP，故其 0 值**不代表** additive 方法本身弱，只反映该数据集的协议形态（**读表时须注意**） |
| §4.3 表中 scBIG 一行 | 其为**跨基因轴迁移**（GRC 基于我们的 5045 基因重聚类，GeneCompass 覆盖率 65.3%），非其最优运行条件——已在表中标注，不应作为其方法能力的最终判定 |

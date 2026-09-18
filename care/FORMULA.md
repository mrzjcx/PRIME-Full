# CARE 公式与输入规格（Formula & Input Spec）

> 代码位置：`care/`（`model.py` / `retrieval.py` / `context.py` / `coverage.py`）
> 本文重点：**逐符号含义 + 需要哪些输入（形状、来源、是否参与预测）**。
> 真实数值算例不在本文重复，见 PRIME-Full 仓库的 `CARE_FORMULA.md`
> （§1.4 条件 `FOXF1+HOXB9` 正例、§2.3 Kang LOSO、§4 端到端流程）。
>
> 所有默认值/行为均取自上述源码，未作推测。

---

## 1. 总公式

```
Δ̂(P, c) =  ① 检索项  +  ② 状态项        ← 两者相加；③ 不进入预测值
         =  Δ̂_retr(P)  +  Δ̂_ctx(c)
```

### ⚠️ 首先澄清一处易误读

公式写作 `Δ̂(P, c)`，但在**当前实现**中，两项是**加性独立**的：

```python
def predict_delta_in_state(self, idx, ctrl_vec):
    base = self.predict_delta(idx)                      # ① 只依赖 P
    if not (self.use_context and self._has_ctx):
        return base
    return self._ctx.predict(ctrl_vec, base=base)        # ② 只依赖 c，与 ① 相加
```

即模型里**没有 `P × c` 交互项**：给不同扰动换同一细胞状态，改变的只是同一个加性偏移。
这是 CARE 表达力的一个硬边界，做"状态×扰动交互"结论时必须注意。

---

## 2. 符号总表

| 符号 | 引入于 | 含义 | 形状 / 取值 | 来源 |
|---|---|---|---|---|
| `P` | ① | 扰动条件：1 或 2 个被扰基因 | `list[int]`，长 1 或 2 | 测试条件 |
| `g` | ① | `P` 中单个被扰基因的索引 | `int` | 同上 |
| `B` | ① | **响应库**：训练集中有单基因扰动的基因集合 | Norman seed0 为 **68** 个 | 训练集 split 的单基因条件 |
| `Δ_g` | ① | 基因 `g` 的**实测**单基因响应 | `[n_out]` = `[5045]` | 该条件 pseudobulk（细胞数加权）− `μ_ctrl` |
| `E` | ① | 外部基因嵌入矩阵 | `[n_gene, d]` = `[5045, 64]` | STRING node2vec；命中约 **51%**（2583/5045） |
| `z_g` | ① | 单位化后的嵌入行 | `[d]`，`‖z_g‖ = 1` | `normalize(zscore(E)_g)` |
| `cos(z_g, z_j)` | ① | 两基因嵌入的余弦相似度 | 标量 ∈ [−1, 1] | 内积 |
| `ω_j` | ① | 邻居权重 | 标量 ≥ 0 | `max(cos(z_g,z_j), 0)^p` |
| `k` | ① | 邻居个数 | 超参，默认 **15** | `RetrievalReuse.k` |
| `p` | ① | 权重幂次 | 超参，默认 **3.0** | `RetrievalReuse.power` |
| `N_k(g)` | ① | `g` 在**库 `B` 内**的 top-k 近邻 | `k` 个索引 | `argtop-k_{j∈B} cos(z_g,z_j)` |
| `Δ̄_B` | ① | 兜底向量 | `[n_out]` | 库内 `Δ_j` 的均值 |
| `c` / `x_c` | ② | 细胞**状态**；该状态下的控制态伪 bulk | `[n_gene]` = `[5045]` | 配对设计数据（如 Kang 的 10 种状态） |
| `z_c` | ② | 状态坐标 | `[n_state]` = `[5]` | `PCA_5(StandardScaler(x_c))` |
| `a(z_c)` | ② | 低秩基系数 | `[r]` | 闭式 `Ridge(z_c)` |
| `B_basis` | ② | 响应低秩基 | `[r, n_out]` | `SVD(Y − μ_resp)` 前 `r` 个方向 |
| `μ_resp` | ② | 训练响应均值 | `[n_out]` | `Y.mean(0)` |
| `r` | ② | 低秩维数 | 默认 `min(5, C−1)`，可被 `context_rank` 覆盖 | 代码内推导 |
| `n_state` | ② | 状态坐标维数 | 超参，默认 **5** | `StateConditioner.n_state` |
| `pos_thresh` | ③ | "正邻居"阈值 | 超参，默认 **0.3** | `CoverageEstimator` |
| `pos_scale` | ③ | 密度归一化尺度 | 超参，默认 **10.0** | 同上 |
| `μ_ctrl` | 校准 / 输出 | 训练集**对照**细胞均值 | `[n_out]` | 训练集 ctrl 细胞 |
| `μ_pert` | 校准 | 训练集**全部扰动**细胞的质心（`O_pert`） | `[n_out]` | 训练集非对照细胞 |
| `s` | 校准 | 全局幅度缩放标量 | 标量 | `‖μ_pert−μ_ctrl‖ / mean_{g∉B}‖δ̂_g‖` |

---

## 3. ① 检索项：展开与分支

```
Δ̂_retr(P) = Σ_{g∈P} δ̂_g                              ← 加性：条件 = 各基因贡献之和

        ┌ Δ_g                                            若 g ∈ B
δ̂_g  = ┤ Σ_{j∈N_k(g)} ω_j·Δ_j / Σ_{j∈N_k(g)} ω_j          若 g ∉ B 且 ‖z_g‖ > 0
        └ Δ̄_B                                            否则（无嵌入 / 无正相似邻居）
```

三条分支在代码里的位置（`care/retrieval.py: predict`）：

```python
if g in mset:                       # 分支 1：已测 → 直接查表
    out[r] = self.bank_[np.where(self.meas_idx_ == g)[0][0]]
    continue
v = self.emb_[g]
if np.linalg.norm(v) < 1e-9:        # 分支 3：无嵌入 → 全局均值
    out[r] = gmean; continue
sim = self.emb_[self.meas_idx_] @ v # 只在库内选邻居
top = np.argsort(-sim)[:self.k]
w = np.clip(sim[top], 0, None) ** self.power
out[r] = (self.bank_[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
```

**三个结构性性质**（决定了 CARE 的能力上限）：

| 性质 | 后果 |
|---|---|
| `δ̂_g` 是已测响应的**凸组合**（权重 ≥0、归一化、和为 1） | 检索**永不产生训练集里没出现过的响应方向** |
| 已测基因**直接查表** | CARE 在已测基因上**严格等于响应库**，因此嵌套于 additive 基线 |
| 近邻**只在库 `B` 内**选（`self.emb_[self.meas_idx_]`） | 不是在全基因集里检索 |

---

## 4. ② 状态项：展开

```
Δ̂_ctx(c) = μ_resp + a(z_c) · B_basis

z_c  = PCA_{n_state}( StandardScaler(x_c) )
a(z_c) = Ridge(z_c)                    ← 闭式：系数矩阵 [r × (n_state+1)]
```

代码（`care/context.py`）：

```python
self._sc  = StandardScaler().fit(X)
self._pca = PCA(n_components=min(self.n_state, X.shape[0]-1, X.shape[1])).fit(...)
r = self.rank or min(Z.shape[1], Y.shape[0] - 1)
self.mean_resp_ = Y.mean(0)
self.basis_ = np.linalg.svd(Y - self.mean_resp_, full_matrices=False)[2][:r]   # [r, n_out]
A = (Y - self.mean_resp_) @ self.basis_.T                                      # [C, r]
self._ridge = RidgeCV(alphas=self.alphas, cv=min(5, n))  或  gcv_mode='svd'
```

**为什么状态必须"连续"**：🔵 Kang 配对设计上 LOSO 泛化 `0.865 → 0.916 (+0.051, p=0.005)`，
而**离散 one-hot 增益 `+0.000`**（LOSO 下对新状态的 one-hot 恒为 0）。

---

## 5. ③ 覆盖度（不进入预测值，仅作输出）

```
cov(g) = ½ [ max_j cos(z_g, z_j)  +  min( #{j∈B : cos(z_g,z_j) > pos_thresh} / pos_scale , 1 ) ]
```
| 分支 | 返回 |
|---|---|
| `g ∈ B` | `1.0` |
| `g` 无嵌入 | `0.0` |
| 否则 | 上式，裁剪到 `[0,1]` |

条件级：`score_gene_pair(i, j) = min(cov(i), cov(j))`（取两基因的**较小**者）。

---

## 6. 幅度校准（可选，默认关闭）

```
s = ‖μ_pert − μ_ctrl‖ / mean_{g∉B} ‖δ̂_g‖
Δ̂ ← s · Δ̂
```

`care/model.py` 明确写了分母**不能**换成"库内单基因 Δ 的平均幅度"
（🔵 Replogle 上实测 1.98× 反而变差）。

---

## 7. 输入规格（这是本文的核心）

### 7.1 必需 —— 缺任何一个都无法预测

| # | 输入 | 形状 | 含义 | 来源 | 进预测的方式 |
|---|---|---|---|---|---|
| 1 | `bank` | `[n_meas, n_out]` = `[68, 5045]` | 训练集**实测单基因响应** `Δ_j` | 训练集单基因条件 pseudobulk − `μ_ctrl` | `fit()` 内建库 |
| 2 | `meas_idx` | `[n_meas]` = `[68]` | 库内基因在**基因轴**上的索引 | 同上 | `fit()` 内定位 |
| 3 | `emb` | `[n_gene, d]` = `[5045, 64]` | 外部基因嵌入 `E` | STRING node2vec（外部先验） | `fit()` 内算余弦 |

```python
m.fit(bank, meas_idx, emb)
```
> `bank` 亦接受**全尺寸** `[5045, 5045]`（绝大多数行为 0），代码按 `meas_idx` 自动抽取。

### 7.2 输出侧必需

| 输入 | 形状 | 用途 |
|---|---|---|
| `μ_ctrl` | `[n_out]` | **不传给 `fit`**；最后加回：`x̂ = μ_ctrl + m.predict_delta(...)` |

### 7.3 仅"条件化（②）"需要

| 输入 | 形状 | 含义 |
|---|---|---|
| `ctrl_states` | `[C, n_gene]` = `[10, 5045]` | **C 个细胞状态**各自的控制态伪 bulk |
| `responses` | `[C, n_out]` = `[10, 5045]` | 各状态下的对应响应 |

```python
m.fit_context(ctrl_states, responses)      # LOSO 必须逐折调用，否则泄漏
d = m.predict_delta_in_state([i, j], ctrl_vec)   # ctrl_vec: [n_gene]
```
> 还需要 `use_context=True`（**默认是 False**）。

### 7.4 仅"幅度校准"需要

| 输入 | 形状 | 含义 |
|---|---|---|
| `ctrl` | `[n_out]` | `μ_ctrl` |
| `pert` | `[n_out]` | `μ_pert` |

```python
m = CARE(calib=True, ctrl=mu_ctrl, pert=mu_pert)   # calib 默认 False
m.fit(bank, meas_idx, emb)                          # 系数 s 在 fit 内算出
```
> `calib=True` 而未给 `ctrl`/`pert` 会直接抛 `ValueError`。

---

## 8. 输出规格

| 调用 | 返回 | 形状 | 含义 |
|---|---|---|---|
| `m.predict_delta([i, j])` | `Δ̂` | `[n_out]` | ctrl 参考的响应；**已乘 `s`** |
| `m.predict_delta_in_state([i, j], ctrl_vec)` | `Δ̂` | `[n_out]` | ① + ② |
| `m.coverage([i, j])` | `cov` | `float ∈ [0,1]` | 两基因覆盖度取 min |
| 条件级完整预测 | `x̂` | `[n_out]` | `μ_ctrl + Δ̂`（**由调用方相加**） |

---

## 9. 超参默认值总表

| 位置 | 参数 | 默认 | 说明 |
|---|---|---|---|
| `CARE.__init__` | `k` | 15 | 透传给 `RetrievalReuse` |
| | `power` | 3.0 | cos 的幂次 |
| | `n_state` | 5 | 透传给 `StateConditioner` |
| | `context_rank` | `None` | 为 `None` 时自动推导 `r` |
| | `use_retrieval` | `True` | 关掉后退化为"纯查表 + 未见置零"（见 §11） |
| | `use_context` | **`False`** | 需显式开启并 `fit_context` |
| | `use_coverage` | `True` | 只影响 `coverage()` 输出 |
| | `calib` | **`False`** | 开启需同时给 `ctrl`/`pert` |
| `RetrievalReuse` | `zscore` | `True` | 先按维 z-score 再单位化（与 `pruned_model` 对齐） |
| `StateConditioner` | `alphas` | `logspace(-4, 3, 30)` | 下界 1e-4（上界太大会严重欠拟合） |
| `CoverageEstimator` | `pos_thresh` | 0.3 | "正邻居"阈值 |
| | `pos_scale` | 10.0 | 密度归一尺度 |

**参数量**：0 个可训练参数 + 闭式部分的 `[r × (n_state+1)]` 系数与 `[r, n_out]` 基。

---

## 10. 完整调用链（含形状标注）

```python
from care import CARE
import numpy as np

# ── 1) 构造 ──
m = CARE(k=15, power=3.0, n_state=5,
         use_retrieval=True, use_context=False, use_coverage=True,
         calib=True, ctrl=mu_ctrl, pert=mu_pert)   # mu_ctrl, mu_pert: [5045]

# ── 2) 拟合（必需）──
m.fit(bank, meas_idx, emb)          # [68,5045] / [68] / [5045,64]
#     内部：zscore → 清零无嵌入行 → 单位化 → 余弦 → （可选）算 s

# ── 3) 预测 ──
d     = m.predict_delta([i, j])     # [5045]  Δ̂（已乘 s）
x_hat = mu_ctrl + d                 # [5045]  完整表达预测

# ── 4)（可选）新细胞状态 ──
m2 = CARE(use_context=True); m2.fit(bank, meas_idx, emb)
m2.fit_context(ctrl_states, responses)                    # [10,5045] ×2
d_c = m2.predict_delta_in_state([i, j], ctrl_vec)         # [5045]

# ── 5)（可选）可信度 ──
cov = m.coverage([i, j])            # float ∈ [0,1]
```

**最小可运行依赖**：仅 ① 时只需 `bank / meas_idx / emb` 三样 + `μ_ctrl`（用于还原 `x̂`）。

---

## 11. 三个实现细节陷阱（都会静默改变结果）

1. **无嵌入行必须在 z-score *之前* 清零。**
   全零行做完 z-score 会变成 `(0−mean)/std` 的**非零**向量，
   从而绕过"无嵌入 → 全局均值"的兜底分支，拿噪声向量去做 kNN。
   代码注释明确标注了这一点（`retrieval.py:42-47`）。

2. **`zscore=True/False` 不是等价实现。**
   `pruned_model` 是先按维 z-score 再归一化；早期的 `RetrievalReuse` 直接归一化原嵌入。
   两者**余弦邻域不同**，会改变预测。默认 `True` 才与 `pruned_model` 对齐。

3. **`use_retrieval=False` 的退化分支与 `Additive` 不是同一个基线。**
   ```python
   return np.sum([self.bank_[meas_pos[g]] if g in meas_pos else np.zeros_like(self.bank_[0])
                  for g in idx], 0)
   ```
   未见基因回退到 **`zeros`**，而 `Additive`（见 PRIME-Compared-Tools）回退到 **`Δ̄`**。
   做消融对比时必须写清用的是哪一个。

---

## 12. 交叉引用

| 内容 | 位置 |
|---|---|
| 真实数值算例（`FOXF1+HOXB9`、Kang LOSO、端到端流程） | PRIME-Full 仓库 `CARE_FORMULA.md` |
| 逐模块完整代码 + 局限 + 意义 | 本目录 `Summary.md` |
| 与 additive / CRP / GlobalMean 等基线的对比 | PRIME-Compared-Tools 仓库 `METHODS.md` |
| 线性基线实现 | PRIME-Compared-Tools 仓库 `compared_baselines.py` |
| CARE 自身测试（12 项） | `test_care.py` |

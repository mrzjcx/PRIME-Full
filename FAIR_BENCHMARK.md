# 公平基准下的分层对比 + 线性基线局限 + 文献出处

> 生成：2026-09-18 ｜ 协议 **P1 = Systema 划分**，Norman2019 seed 0
> **公平性保证**：所有方法限定在**条件交集**上比较（10 个方法都有预测的条件 = **101 条**），
> 同一基因轴（5045）、同一指标实现（`analysis/unified_table.py`）。
> ⚠️ 单 seed；3-seed 版本见 §4 的差异说明。
> 复现：`python3 -u analysis/unified_table.py --protocol p1 --seeds 0 --methods ...`

---

## 1. 主表：分层 × 指标（条件交集 n=101）

### 1.1 0-seen（n=16 条件）

| 方法 | `corr_all_allpert` ↑ | `corr_20de_allpert` ↑ | `mse_20de` ↓ | `corr_all` ↑ | `R²_w(Δ)` ↑ | `PDS` ↑ | `L2` ↓ |
|---|---|---|---|---|---|---|---|
| **v33**（深度，自研） | **0.3377** | **0.5320** | 0.2870 | 0.5578 | **0.1191** | 0.6029 | **3.9252** |
| v31（线性检索） | 0.3242 | 0.5044 | **0.2687** | 0.5493 | 0.1207 | 0.6476 | 4.0268 |
| **PRIME-F1** | 0.2995 | 0.5221 | 0.2730 | **0.5628** | 0.1147 | **0.6606** | 4.1152 |
| CARE (pf_m) | 0.2659 | 0.4356 | 0.3081 | 0.5294 | 0.0170 | 0.6395 | 4.3087 |
| scBIG | 0.2388 | 0.1177 | 0.4126 | 0.4879 | −0.0021 | 0.6031 | 4.1579 |
| additive | 0.2384 | 0.4014 | 0.3322 | 0.5420 | −0.0480 | 0.4698 | 4.1529 |
| SLIM | 0.1852 | 0.4655 | 0.3822 | 0.4947 | **−0.2753** | 0.5819 | 5.3067 |
| GEARS | 0.1681 | 0.4320 | 0.3281 | 0.4577 | 0.0605 | 0.5911 | 4.9677 |
| matching-mean | −0.1587 | −0.3462 | 0.4136 | 0.5236 | −0.0746 | 0.4440 | 4.3485 |
| nonctl-mean | −0.1587 | −0.3462 | 0.4136 | 0.5236 | −0.0746 | 0.4440 | 4.3485 |

### 1.2 1-seen（n=47 条件）

| 方法 | `corr_all_allpert` ↑ | `corr_20de_allpert` ↑ | `mse_20de` ↓ | `corr_all` ↑ | `R²_w(Δ)` ↑ | `PDS` ↑ | `L2` ↓ |
|---|---|---|---|---|---|---|---|
| **PRIME-F1** | **0.6384** | **0.7242** | **0.2298** | **0.7723** | **0.4620** | **0.8859** | **3.5817** |
| CARE (pf_m) | 0.6349 | 0.7105 | 0.2439 | 0.7601 | 0.4156 | 0.8850 | 3.7026 |
| v33 | 0.6198 | 0.6961 | 0.2493 | 0.7546 | 0.4315 | 0.8325 | 3.6770 |
| additive | 0.6125 | 0.6914 | 0.2635 | 0.7563 | 0.3831 | 0.8325 | 3.7201 |
| v31 | 0.6078 | 0.6941 | 0.2450 | 0.7388 | 0.4227 | 0.8423 | 3.8323 |
| matching-mean | 0.4690 | 0.4745 | 0.4100 | 0.7458 | 0.2055 | 0.5820 | 4.2120 |
| scBIG | 0.4459 | 0.5086 | 0.4172 | 0.6524 | 0.1124 | 0.6396 | 4.3506 |
| GEARS | 0.3429 | 0.6297 | 0.3192 | 0.5750 | 0.2372 | 0.6882 | 5.0515 |
| SLIM | 0.3367 | 0.5464 | 0.3785 | 0.5839 | 0.1000 | 0.6682 | 4.7210 |
| nonctl-mean | −0.0865 | −0.3190 | 0.5526 | 0.5675 | −0.0569 | 0.4266 | 4.8451 |

### 1.3 2-seen（n=13 条件）

| 方法 | `corr_all_allpert` ↑ | `corr_20de_allpert` ↑ | `mse_20de` ↓ | `corr_all` ↑ | `R²_w(Δ)` ↑ | `PDS` ↑ | `L2` ↓ |
|---|---|---|---|---|---|---|---|
| **additive**（零参数） | **0.8550** | 0.9281 | 0.1362 | 0.9112 | 0.7906 | 0.9642 | 3.4427 |
| **PRIME-F1** | **0.8550** | 0.9281 | 0.1362 | 0.9112 | 0.7906 | 0.9642 | 3.4427 |
| CARE (pf_m) | 0.8539 | **0.9296** | 0.1766 | 0.9112 | 0.7377 | **0.9695** | 3.7762 |
| v33 | 0.8343 | 0.9264 | **0.1088** | 0.8915 | **0.8021** | 0.9609 | **3.3865** |
| v31 | 0.8078 | 0.9163 | 0.1305 | 0.8660 | 0.7446 | 0.9582 | 3.8353 |
| matching-mean | 0.7692 | 0.8573 | 0.2782 | 0.9019 | 0.6026 | 0.7109 | 3.7117 |
| SLIM | 0.7200 | 0.8859 | 0.2442 | 0.8246 | 0.5613 | 0.7513 | 3.7416 |
| scBIG | 0.7111 | 0.7641 | 0.2272 | 0.8440 | 0.6006 | 0.7477 | 3.6124 |
| GEARS | 0.5712 | 0.7699 | 0.1689 | 0.7196 | 0.5580 | 0.8727 | 5.1614 |
| nonctl-mean | −0.2100 | −0.4212 | 0.8126 | 0.5922 | −0.0911 | 0.3176 | 6.0376 |

### 1.4 1-gene（n=25 条件）

| 方法 | `corr_all_allpert` ↑ | `corr_20de_allpert` ↑ | `mse_20de` ↓ | `corr_all` ↑ | `R²_w(Δ)` ↑ | `PDS` ↑ | `L2` ↓ |
|---|---|---|---|---|---|---|---|
| **v33** | **0.2886** | 0.0775 | 0.2707 | **0.5635** | **0.1190** | 0.7303 | **3.2640** |
| v31 | 0.2671 | 0.1091 | 0.2651 | 0.5354 | 0.1121 | **0.7431** | 3.3150 |
| additive | 0.2635 | −0.0338 | 0.2878 | 0.5565 | 0.0430 | 0.6821 | 3.3217 |
| PRIME-F1 | 0.2565 | **0.1684** | **0.2629** | 0.5618 | 0.0639 | 0.7138 | 3.3487 |
| CARE (pf_m) | 0.2549 | 0.1800 | 0.2667 | 0.5270 | 0.0635 | 0.7366 | 3.3833 |
| SLIM | 0.1770 | 0.2008 | 0.3592 | 0.3457 | **−1.1439** | 0.7579 | 5.4875 |
| scBIG | 0.1720 | −0.0695 | 0.3103 | 0.4988 | −0.1785 | 0.7272 | 3.5889 |
| GEARS | 0.1383 | 0.1755 | 0.2688 | 0.4326 | 0.0470 | 0.7203 | 3.8304 |
| matching-mean | 0.0697 | −0.2845 | 0.2926 | 0.5110 | −0.0117 | 0.6783 | 3.4256 |
| nonctl-mean | 0.0697 | −0.2845 | 0.2926 | 0.5110 | −0.0117 | 0.6783 | 3.4256 |

---

## 2. 从这张表能读出的五条结论

1. **2-seen 上零参数 `additive` 与最优深度模型完全同分**（0.8550 / 0.1362 / 0.7906）。
   → 在 2-seen 上报告"超过 GEARS（0.5712）"**不构成方法学贡献**。
2. **未见基因轴（0-seen / 1-gene）才是分水岭**：0-seen 上首位与末位相差 **0.496**（0.3377 vs −0.1587）；
   而 2-seen 上除负对照外全部挤在 0.57–0.86。
3. **两条线性基线各有一个"崩点"**：
   - `SLIM` 的 `R²_w(Δ)` 在 0-seen **−0.2753**、1-gene **−1.1439**（尺度严重错位）
   - `matching-mean`/`nonctl-mean` 在 0-seen 为 **−0.1587**（低于"什么都不学"）
4. **外部深度方法在未见基因轴上普遍不占优**：scBIG 0-seen 0.2388、1-gene 0.1720；
   GEARS 0.1681 / 0.1383 —— 都被零参数 `additive`（0.2384 / 0.2635）压住。
5. **PRIME-F1 的最优分层是 1-seen（0.6384，全场第一）**；而在 0-seen / 1-gene 上 v33 领先。
   → 说明"哪一版最强"依赖分层，**不能只看总体均值**。

---

## 3. 各个线性基线的局限（逐条附实测依据）

### 3.1 `nonctl-mean`（非对照均值）

**公式** `Δ̂(P) = μ_pert − μ_ctrl`（对所有条件输出同一向量）

| 局限 | 实测 |
|---|---|
| 完全忽略条件身份 → 零判别力 | 0-seen −0.1587、1-gene 0.0697、2-seen −0.2100 |
| **在 ctrl 参考口径下"看起来能用"** | `corr_all` = 0.5236–0.5922（远高于其 `corr_all_allpert`） |

**唯一用途**：负对照，暴露"口径本身能制造多少分"。

### 3.2 `CRP`（共同响应程序）

**公式** `Δ̂(P) = mean_{c∈C_train}(μ_c − μ_ctrl)`

| 局限 | 依据 |
|---|---|
| 条件无关（与 nonctl-mean 同病，差别只是按条件平均 vs 按细胞平均） | 🟢 本会话 M1：`corr_all` 0.51–0.64 而 `corr_all_allpert` ≈ 0 |
| **在 Systema 的 O_pert 参考口径下结构性为 0** | 因为 O_pert 就是从预测与真值中同时减掉的量 |

**价值**：正因为它在 `corr_all_allpert` 上恒为 0，才证明该指标**已剥离**共同响应程序。

### 3.3 `global-mean`（库均值兜底）

**公式** `Δ̂(P) = mean_{j∈B} Δ_j`

| 局限 | 实测 |
|---|---|
| 完全不用相似度 → 对**所有未见基因输出同一回答** | 🟢 严格留一 `corr` = 0.4567/0.4275/0.4787（3 seeds） |
| **它是"检索类方法"的真正对手** | 🟢 CARE 的 cos³ 核 = 0.4291/0.4340/0.4817，**p = 0.19/0.89（无显著差别）** |
| 在 DixitCombo 上**反超 CARE** | 🟢 CARE 0.1280 vs global-mean **0.2117**（差 −0.0837） |

### 3.4 `matching-mean`（GEARS 评测协议中的基线）

**公式** `Δ̂(P) = mean_{g∈M(P)} Δ_g`（`M(P)` = 条件中已测的基因）

| 局限 | 实测 |
|---|---|
| **求均值而非求和 → 抹掉叠加幅度，不可加** | 🟢 2-seen 0.7692 vs additive 0.8550（**−0.086**） |
| 全未测时退化为全局均值 | 1-gene 0.0697 |
| 在 0-seen 上为负 | −0.1587 |

### 3.5 `additive`（GEARS 同名基线）

**公式** `Δ̂(P) = Σ_{g∈P} δ_g`，未测回退 `Δ̄`

| 局限 | 实测 |
|---|---|
| **不建模任何交互** | 🟢 2-seen 已是其上限场景（0.8550），无法再提升 |
| 未见基因只能回退全局均值 | 1-gene 0.2635（其中 0.0111 来自"纯 CRP"，见本会话 M1） |
| **在 2-seen 上与深度模型同分** | 说明 2-seen 的分数几乎全来自"已测相加" |

**价值**：它是**必须报告的下限**——任何模型在 2-seen 上赢不过它就没有贡献。

### 3.6 `CARE`（检索 + 状态条件化 + 覆盖度）

| # | 局限 | 实测依据 |
|---|---|---|
| 1 | **δ̂ 是已测响应的凸组合 → 永不产生训练集没出现过的响应方向** | 代码结构（权重全正、归一化） |
| 2 | **检索在未见基因上不优于"直接输出全局平均"** | 🟢 cos³ 0.4291/0.4340/0.4817 vs 全局均值 0.4567/0.4275/0.4787，**p=0.19/0.89**；🔵 41 个未见单基因条件：真实邻居 0.5391 / 随机 0.4462 / 全局平均 **0.5485（p=0.71）** |
| 3 | 不建模交互 | 🔵 组合交互项实测命中 **0/76**；`--no-interaction` 与默认输出 `max|Δ| = 0.000000` |
| 4 | 依赖外部先验且覆盖率有限 | 🟢 STRING 嵌入覆盖 46.4%（范数口径）/51.2%（key 命中口径）；响应库 68/5045 ≈ **1.3%** |
| 5 | 幅度校准只是一个全局标量 | 代码 `self._calib_s` 为单个 float |
| 6 | **弱效应数据集上失效** | 🟢 TianCRISPRi 0.0063（p=0.38 n.s.）、TianCRISPRa 0.0773（p=0.25 n.s.） |
| 7 | **可能输给零参数基线** | 🟢 DixitCombo 0.1280 < global-mean 0.2117 |
| 8 | 状态条件化需配对设计且信噪比足够 | 🔵 收益随状态效应信噪比 R 上升（r=+0.92）；SciPlex2 有配对但 R 不足 → 无增益 |
| 9 | 状态项与扰动**加性独立**，无 `P×c` 交互 | 代码：`predict_delta_in_state = base + ctx.predict(...)` |

**适用边界判据**（🟢 7 数据集）：与数据集**平均效应强度** `r=+0.780 (p=0.038)`；
与库大小 `r=+0.509 (p=0.244)`、测试条件数 `r=+0.473 (p=0.283)` —— **均不显著**。
→ 检索的前提是"有信息可复用"；响应本身信噪比不足时，复用同样没有信息。

### 3.7 `SLIM`（闭式 Ridge + STRING 嵌入）

**公式** `Y = G @ W @ Pᵀ + b`

| 局限 | 实测 |
|---|---|
| **尺度严重错位** → `R²_w(Δ)` 在 0-seen **−0.2753**、1-gene **−1.1439** | 🟢 本会话 P1 实测 |
| `P` 按扰动基因嵌入查表 → 未见基因只能靠嵌入外推 | 0-seen 0.1852、1-gene 0.1770 |
| 其强项在**已见单基因 + 组合** | 🟢 2-seen **0.7200**，与其论文 `combo_seen2 = 0.770` 量级一致 |
| 基取自**表达谱 PCA**（非响应 Δ）→ 预测的是平均表达而非 Δ | 代码结构 |

### 3.8 `ClosedFormRidge`（自研，与 SLIM 同族）

| 局限 | 实测 |
|---|---|
| 线性映射 → 无法表达基因间交互或非线性知识组合 | 🟢 严格留一 0.4863/0.4631/0.5173，与 SLIM 同量级 |
| 低秩输出头（rank r）限制可表达方向数 | 🟢 主模型消融：rank 4 > 8 > 16 > 32 |

**它的价值**：提供"线性可学"的**上限参照**——深度模型若超不过它，说明增益不来自非线性。
🟢 负对照：特征行打乱后**精确塌回全局均值**（p=0.75/0.06/0.21）。

### 3.9 `CARE+`（pf_cm）

| 局限 | 依据 |
|---|---|
| **只在 2-gene 条件下有定义**（无 1-gene 输出） | 🟢 预测 CSV 仅 227 行（3 seeds × 2-gene） |
| 交互项来自"邻居对实测组合残差加权"，仍需训练集中有可迁移的组合 | 🔵 代码结构 |

---

## 4. 与 3-seed 结果的差异（诚实说明）

本文是 **seed 0 + 条件交集（n=101）**；§3.5 中的 3-seed 表（P1，各方法自身条件）显示：

| 分层 | seed0 交集（本文） | 3 seeds（各自条件） |
|---|---|---|
| 2-gene all | PRIME-F1 0.6041（n=76） | PRIME-F1 **0.6173**（n=227） |
| 0-seen | v33 **0.3377** > PRIME-F1 0.2995 | CARE+ 0.3473 ≈ PRIME-F1 0.3469 |
| 1-gene | v33 **0.2886** > PRIME-F1 0.2565 | PRIME-F1 **0.2862** > CARE 0.2605 |

→ **"哪一版最强"随 seed 与条件集变化**，差异在噪声量级（0-seen 的 3-seed std 达 ±0.07）。
**任何结论都必须用 3-seed mean±std 报告，并做配对检验**，不能凭单 seed 排序。

---

## 5. 各方法对应的论文

### 5.1 被对比的外部方法

| 方法 | 论文 | 出处 |
|---|---|---|
| **GEARS** | Roohani Y, Huang K, Jiang J, et al. *Predicting transcriptional outcomes of novel multigene perturbations with GEARS.* | **Nature Biotechnology** 42:927–935 (2024). doi:10.1038/s41587-023-01905-6 |
| **CPA** | Lotfollahi M, Klimovskaia Susmelj A, De Donno C, et al. *Predicting cellular responses to complex perturbations in high-throughput screens.* | **Molecular Systems Biology** 19:e11517 (2023). doi:10.15252/msb.202211517 |
| **scGPT** | Cui H, Wang C, Maan H, et al. *scGPT: toward building a foundation model for single-cell multi-omics using generative AI.* | **Nature Methods** 21:1470–1480 (2024). doi:10.1038/s41592-024-02201-0 |
| **scBIG** | Ruan J, Quan R, Yang Z, Xu L, Yang Y. *Beyond Independent Genes: Learning Module-Inductive Representations for Gene Perturbation Prediction.* | **ICML 2026**; arXiv:2602.04901 |
| **SLIM** | Hu D, Schaap-Johansen A-L, Villarroel J, et al. *SLIM: a small linear model with STRING embeddings for single-cell genetic perturbation prediction.* | **bioRxiv** (2026). doi:10.64898/2026.08.07.743481 |

### 5.2 先验知识来源

| 先验 | 论文 | 出处 |
|---|---|---|
| **STRING 网络嵌入**（CARE / SLIM / PRIME-F1 共用的那份 64 维文件） | Hu D, Schaap-Johansen A-L, Villarroel J, et al. *Molecular maps of diseases from omics data and network embeddings.*（**该文用 node2vec 表示 STRING 网络**，SLIM 将其蛋白 ID 映射为基因符号后打包） | **npj Systems Biology and Applications** 12(1):122 (2026). doi:10.1038/s41540-026-00746-8 ｜代码 github.com/larsjuhljensen/net2rank |
| **STRING 数据库本体** | Szklarczyk D, et al. *The STRING database in 2023.* | **Nucleic Acids Research** 51:D638–D646 (2023)（v12.0 数据文件） |
| **node2vec** | Grover A, Leskovec J. *node2vec: Scalable Feature Learning for Networks.* | **KDD 2016**, pp. 855–864 |

### 5.3 评估协议与指标来源

| 项 | 论文 | 出处 |
|---|---|---|
| **Systema 协议**（`corr_all_allpert` 等） | Viñas Torné R, et al. *Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation.* | **Nature Biotechnology** 44:1050–1059 (2026). doi:10.1038/s41587-025-02777-8 |
| **Mejia `R²_w(Δ)` / mode collapse** | Mejia GM, Miller HE, Leblanc FJA, et al. *Diversity by Design: Addressing Mode Collapse Improves scRNA-seq Perturbation Modeling on Well-Calibrated Metrics.* | **ICML 2025**; arXiv:2506.22641 |
| **"线性基线不输深度模型"**（本项目叙事的文献支撑） | Ahlmann-Eltze C, Huber W, Anders S. *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.* | **Nature Methods** 22:1657–1661 (2025). doi:10.1038/s41592-025-02772-6 |
| 同上（简单对照基线） | Wong DR, et al. *Simple controls exceed best deep learning algorithms and reveal foundation model effectiveness for predicting genetic perturbations.* | **Bioinformatics** 41:btaf317 (2025). doi:10.1093/bioinformatics/btaf317 |

### 5.4 数据集与自研方法的出处

| 项 | 出处 |
|---|---|
| **Norman2019** | Norman TM, et al. *Exploring genetic interaction manifolds constructed from rich single-cell phenotypes.* **Science** 365:786–793 (2019). doi:10.1126/science.aax4438 |
| **Kang2017**（CARE 状态条件化用） | Kang HM, et al. *Multiplexed droplet single-cell RNA-sequencing using natural genetic variation.* **Nature Biotechnology** 36:89–94 (2017). doi:10.1038/nbt.4042 |
| **Replogle**（跨数据集边界实验） | Replogle JM, et al. *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq.* **Cell** 185:2559–2575 (2022). doi:10.1016/j.cell.2022.05.013 |
| **响应对齐 / 0-seen 思路来源** | Molina A, Zhang X. *Perturbation response decomposition enables biologically aligned generalization to unseen perturbations and cellular contexts.* **bioRxiv** (2026). doi:10.64898/2026.07.24.740459 |
| **CARE / additive / CRP / global-mean / matching-mean / nonctl-mean** | **本项目自研或按 GEARS 评测协议复现** —— 无独立论文；`additive` / `matching-mean` / `nonctl-mean` 的名称沿用 GEARS 及其后续 benchmark 的通用叫法 |

> ⚠️ **DOI 状态**：以上出处取自本项目 `PAPER_DRAFT.md` 的参考文献表（该表由三个独立检索 agent 交叉核对），
> **投稿前需逐条用 Crossref/doi.org 再验证**。SLIM 的 bioRxiv DOI（`10.64898/2026.08.07.743481`）
> 取自其官方 README；STRING 嵌入来源论文（npj Syst Biol Appl 2026, 12(1):122）本会话已通过
> Zenodo 记录与摘要**逐字核实**（摘要原文写 "we represent using node2vec embedding"）。

---

## 6. 复现

```bash
cd /workspace/code-dsh/PRIME-full
# 1) 生成各方法预测（示例：SLIM）
python3 -u analysis/slim_run.py --seed 0 --K 10 --lambda-reg 0.1
# 2) 统一入表（所有方法同一套指标实现）
python3 -u analysis/unified_table.py --protocol p1 --seeds 0 \
    --methods slim primef1 pf_m v31 v33 gears additive matching-mean nonctl-mean scbigp1 \
    --out results/unified_p1_slim.csv
# 3) 条件交集 + 分层（本文 §1 的表）
#    见 results/unified_p1_slim.csv，按 (method, kind, n_seen) 分组
```

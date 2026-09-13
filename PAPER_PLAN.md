# 论文方案：What Can and Cannot Be Predicted About Combinatorial Perturbation Responses

> 状态: Round 4 综合稿 ｜ 依据: `RESEARCH_DIRECTION.md` 的 11 条实测发现（全部脚本可复跑）
> 定位: **边界 + 可信度**论文（非"更强的新模型"），直接对话当前四条文献线
> 备选标题:
> - *Limits of Prior Knowledge for Combinatorial Perturbation Prediction: A Quantitative Boundary Study*
> - *Reliable vs. Unreliable: What Benchmark Protocols Make Unmeasurable in Perturbation Prediction*

---

## 1. 一句话贡献

在统一协议下（6 数据集 × 官方 Systema 指标 + 校准后指标 + 质心判别）给出扰动响应预测的
**定量边界**：哪些量可以预测、上限是多少、以及标准基准协议**在结构上使哪些量不可测**。

---

## 2. 摘要草稿（英文）

> Predicting transcriptional responses to combinatorial gene perturbations is a central goal of
> virtual-cell modelling, yet recent benchmarks disagree on whether deep models outperform simple
> baselines. We argue that this disagreement is partly a measurement problem, and we quantify
> *what is predictable at all*. Using six datasets under a single protocol, we establish four
> boundaries. **(i)** The non-additive interaction term is large — its magnitude is 48.7% of the
> additive term and it is systematically *anti-correlated* with it (cos = −0.372) — but only a
> narrow slice of it is reachable from static gene-pair priors: decomposing the interaction into
> components parallel and perpendicular to the additive term shows that 66.8% of its error lies in
> the perpendicular component, and the best predictor over STRING, GO, co-expression and network
> topology features is a single scalar, the additive magnitude ‖Δ_A+Δ_B‖, capping achievable
> improvement at **16.2%** MSE. **(ii)** This negative result is robust: five independent tests
> (direction AUC 0.553; per-split ridge ablation; in-model feature ablation; marginal-contribution
> decomposition; adding co-expression) all show that static gene-pair knowledge does not predict
> interaction *direction*. **(iii)** Retrieval from measured single-gene responses remains a strong
> and free reliability signal: retrieval-bank *coverage* stratifies prediction error by **3.21×**
> (Spearman −0.517), while conformal prediction provides **zero** coverage under combinatorial shift
> (0% at a nominal 90%), because the standard simulation split cannot construct a calibration set
> with the same joint difficulty structure as the test conditions. **(iv)** Under calibrated metrics
> the failure modes are opposite in sign: additive and graph-based models collapse onto the mean
> (up to 0.58 pairwise cosine), whereas retrieval models **over-disperse** (0.067 vs. ground-truth
> 0.079) — a third failure mode not previously reported. We release all code, splits and the
> boundary measurements, and argue that benchmark protocols should report *predictability* rather
> than aggregate correlation.

**中文要点**：交互项很大但只有 16.2% 可从静态先验获得；五次独立检验证明网络先验预测不了方向；
检索库覆盖度是免费且有效的可信度分数（3.21× 分层）；共形覆盖率在组合 shift 下为 0%（结构性原因）；
校准后指标揭示检索法是"过度离散"而非"坍缩到均值"——第三种失效模式。

---

## 3. 与四条关键文献线的差异化

| 文献 | 他们做了什么 | 我们补了什么 |
|---|---|---|
| **Ahlmann-Eltze 2025** (Nat Methods) — 深度模型打不过加性基线 | 证明"赢不了"，报告 4.06% 基因值显著非加性 | **为什么**赢不了：交互项 66.8% 在垂直分量、静态先验上限 16.2% |
| **Mejia 2025** (ICML) — 指标未校准导致 mode collapse | 提出 WMSE / R²_w + 正负基线 | 在他们指标下发现**第三种失效模式（过度离散）**；并给出 Replogle 上所有方法 R²_w 严重为负 |
| **Miller 2025 / Heidari 2026** — 指标坏了，校准后深度模型能赢 | 指出指标缺陷 | 我们的结果**独立复现**其前提（GEARS 校准后 R²_w = −0.486），并进一步指出**边界**而非仅指标 |
| **Systema 2026** (Nat Biotech) — systematic variation 抬高指标 | 分离真实扰动信号 | 用其官方指标 + 我们的质心判别双口径，给出**逐组件的定量上限**；并发现**协议使共形校准不可行** |
| **Molina & Zhang 2026** — 响应分解，明确不建模交互项 | 识别交互项但退回线性/MLP | **正面攻击交互项**：给出其几何分解与可预测性上限 |

> 与我们自己前作的关系：PRIME-F-P/M（纯检索、0 训练）是本文的**基线**；
> 本文不主张"更强"，而主张"边界"。这避免了与四个阵营任何一方直接冲突。

---

## 4. 论文大纲

### 第 1 章 引言
- 领域现状：两阵营 + 裁判（Camp A 基线赢 / Camp B 指标坏了 / Systema 解释机制）
- 缺口：**无人量化"究竟什么可预测、上限多少"**
- 本文贡献四条（见摘要 i–iv）

### 第 2 章 方法：统一协议与三种口径
| 口径 | 指标 | 为什么需要 |
|---|---|---|
| Systema 官方 | `corr_all_allpert` / `corr_20de_allpert` / `mse_20de` | 与基线可比 |
| 校准后（Mejia 2025） | `WMSE` / `R²_w(Δ)`（参考 = μ_all，DEG-aware 权重） | 抗 mode collapse |
| 判别性 | `centroid_acc` + **幅度归一化版** / `centroid_rank` | 传统 corr 对幅度不敏感 |
| 可信度 | 检索库覆盖度；共形覆盖率 | 回答"能不能信" |

数据集：Norman2019 / Adamson2016 / Replogle K562 / Replogle RPE1 / Tian CRISPRi / Tian CRISPRa
（后三个为本项目新接入，scPerturb → Systema 格式，协议复刻官方 processing notebook）

### 第 3 章 结果 A：交互项很大，但静态先验只能触及 16.2%
- 图 1：`‖I‖/‖Δ_A+Δ_B‖ = 0.487`（首次报告）+ `cos(I, add) = −0.372`
- 图 2：几何分解 —— `I_par` 33.2% / `I_perp` 66.8%
- 表 1：特征消融（`I≡0` 0% → 全局平均 7.31% → `‖add‖` 15.81% → 7 特征 16.22%）
- **五次独立检验的汇总表**（方向 AUC / 逐 split / 模型内 / 边际贡献 / 共表达）

### 第 4 章 结果 B：检索是有效基线，覆盖度是免费的可信度分数
- 表 2：6 数据集 × 3 口径的完整对比（含 PRIME-F-CM 与消融）
- 图 3：覆盖度四分位分层（误差 0.562 → 0.175，**3.21×**；Spearman −0.517）
- 覆盖度随未见程度单调：2-seen 1.000 / 1-seen 0.840 / 0-seen 0.752

### 第 5 章 结果 C：标准协议使共形校准不可行（结构性）
- 表 3：三种校准集构造全部失败（26.3% / ~0% / 0%，名义 90%）
- 根因：校准集与测试集的覆盖度分布**不重叠**（1.000 vs 0.752）
- 论证：模拟 split 下训练集的双基因条件两基因按定义都已测 ⇒ 无法构造同构校准集
- **这一章是本文最有冲击力的方法论批评**

### 第 6 章 结果 D：校准后指标揭示第三种失效模式
- 表 4：Replogle 上所有方法 R²_w 严重为负（GEARS −3.35）
- 图 4：collapse 诊断 —— 加性/GEARS 坍缩（Adamson 上 0.683）vs 检索法过度离散（低于真值）
- 讨论：为什么"排序正确"不等于"方法有用"

### 第 7 章 讨论与边界
- **可预测的**：加性项、响应落点判别（centroid_rank 0.0662 为全项目最优）、覆盖度
- **不可预测的（当前先验下）**：交互项方向（66.8% 垂直分量）、细胞状态依赖（数据无功效）
- **协议限制**：共形覆盖率不可得；Norman 三 split 表达值相同 ⇒ "3-seed"不是生物学重复
- 未来工作：需要**独立实验批次**才能判定 I_perp 是不可约噪声还是未触及的真信号

### 第 8 章 结论
基准报告应给出**可预测性**而不只是聚合相关系数。

---

## 5. 已知的反驳与我们的应对

| 审稿人可能说 | 应对 |
|---|---|
| "这只是又一个负结果" | 我们提供的是**可证上界**（16.2%）与**几何分解**（66.8% 垂直）——不是"某模型输了"，而是"这类方法最多能到多少" |
| "共形失败是你实现不好" | 我们给出**根因**（覆盖度分布不重叠）与**三种构造的对照**，并证明是协议结构问题；2-seen 子集覆盖 97.7% 说明机制本身正确 |
| "16.2% 只是你的特征不够好" | 我们已测 5 类特征（STRING/GO/共表达/拓扑/幅度），并在发现 11 中给出**共表达也有害**；且理论上 I_perp 需要基因对特异机制知识，而这类知识的公开来源（共表达/PPI/GO）已全部覆盖 |
| "Replogle R²_w 为负说明你方法太弱" | 所有方法都为负（含 GEARS），这正是我们的论点：**标准协议下的指标不能区分方法** |

---

## 6. 投产清单（距投稿还差什么）

| 项 | 状态 |
|---|---|
| 6 数据集 × 3 口径的完整表 | ⚠️ 部分：Systema 与质心口径已全；**校准指标仅 Norman/Adamson/Replogle K562**，需补 RPE1/Tian |
| PRIME-F-CM 的校准指标 | ❌ 未跑 |
| 交互项几何分解图 | ❌ 未画 |
| 覆盖度分层图 | ❌ 未画 |
| 五次独立检验汇总表 | ✅ 数据齐（可整理） |
| 代码与 splits 发布 | ⚠️ 脚本齐（`audit_probe/` + `experiments/`），需整理成可发布结构 |
| 英文写作 | ❌ 未开始 |

**结论：故事已成型且有数据支撑；剩余是补齐两张表、两张图与英文写作。**

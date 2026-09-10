# 0-Shot 扰动泛化（未见基因 / 未见组合）方法调研：2023–2026

> **任务背景**：PRIME-F（基因嵌入 + 图先验 + 交互融合 + 注意力门控）在 Norman2019 上
> 1-seen corr 0.530 / 2-seen 0.809（均超 GEARS），但 **0-seen 仅 −0.027**（GEARS 0.231）。
> 已试无效：PPI 全图扩散、GO 二部图扩散、2 跳扩散、top-k STRING 稀疏扩散、GO-Jaccard 图聚合（无残差）、
> 响应对齐头（linear/MLP）、低秩谱对齐、图并集。
> 唯一有效：GO-Jaccard 无残差聚合（0.067 → 0.142）。
>
> **调研日期**：2026-09-10　**范围**：2023–2026（重点 2025–2026）　**产出**：44 篇 PDF + 19 个代码仓库
>
> **重要前提**：本调研中相当一部分是 **bioRxiv / arXiv 预印本**（2026 年），尚未同行评审；其自报数字
> 口径（Pearson Delta on pseudobulk vs Systema corr）与本项目**不一致**，不可直接横向比较。
> 表中"是否已有 Norman2019 结果"列已标注口径。

---

## 0. 结论摘要（TL;DR）

**一句话诊断**：PRIME-F 的 0-seen = −0.027 不是"泛化不够好"，而是**模型对未见基因根本没有产生任何基因特异信号**
（负相关 ≈ 输出与真值无关，甚至被模板/噪声反相关）。因此**任何只在 embedding 空间做图传播的方案都不可能救它**——
必须让未见基因在**响应空间（Δ 表达）**里直接获得一个非零、有生物学依据的估计。

**三条最强证据链**：

1. **检索 > 预测**：Valence Labs/Recursion 的 KG-Reasoning-LLM 证明，**知识图谱上的 K 近邻（对邻居已测 Δ 取均值）
   在 OOD 未见扰动预测上击败几乎所有方法（仅次 TxPert）**；LGR 进一步指出"**retrieval quality 而非 predictor
   complexity 才是 zero-shot 的关键瓶颈**"。这是最便宜、最可能立刻把 −0.027 变成正数的机制。
2. **分解 + 对齐 > 堆架构**：AITHYRA 的 ResponseDecomposition **恰好在 Norman 上按"组合中单基因是否见过"分层**，
   结论是：两个基因都未见时，**响应对齐的 DepMap coessentiality Ridge/MLP 保留预测信号，而 SOTA（MORPH）反而退化**；
   可学习信号是**低秩的（20–50 个 PC 饱和）**。这几乎是本项目 0-seen 场景的**直接对照实验**。
3. **扩散 = 低通滤波 = 理论上被信息上限卡死**：Altos Labs 的 ProjectionBasis 证明 **r² ≤ VE（基所解释的方差）**；
   基因网络的**低通特征基只捕捉 10–12%** 的信号，而 **graph wavelets（含高频模态）恢复 ~88%**。
   GeneGeoFlow 进一步实测：**显式图传播（explicit propagation）无稳定增益**，而"扰动条件化的多尺度谱几何"
   把 Norman strict holdout（移除基因及其全部条件）从 **0.1450 → 0.8153**。
   → **这解释了 PRIME-F 全部失败尝试的共同病因：全图扩散 / 2 跳扩散 / 稀疏扩散都是低通算子。**

**最值得尝试的 3 个机制**详见 §4。

---

## 1. 主表：方法 × 机制 × 对 0-seen 的价值 × 落地难度

> 路径约定：PDF 均在 `ref-papers/`，代码均在 `ref-code/`（相对 `PRIME-F/`）。
> "Norman2019 结果"列：`✅系统a口径`＝与本项目协议一致或可对齐；`✅自定义split`＝论文有 Norman 实验但 split 不同；
> `⚠️仅严格holdout`＝有但口径不同；`❌`＝无。

### 1.1 检索式 / 最近邻响应迁移（方向 1）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 0-seen 价值 | 落地难度 | Norman2019 结果 |
|---|---|---|---|---|---|---|---|
| **KG-Reasoning-LLM** (Fawkes/Hartford, Valence+Recursion) | 2026 arXiv 2606.08816 | `KG-Reasoning-LLM-Predictors.pdf` | — | **Graph neighbour predictor**：未见基因的 Δ = 其知识图谱邻居（STRING+GO+2 个扰动图谱，邻域>20 则按权重截断）**已测 Δ 的均值**；再用 RL 训练的 reasoning LLM 增删邻居集合。LLM 先验把不可解的 O(2^{n²}) 图搜索限制在合理候选边 | **极高** | **极低**（kNN 部分 ~50 行；RL 部分可略） | ❌（Replogle 4 细胞系，含 unseen perturbation OOD） |
| **LGR** (Genentech) | ICLR 2026 MLGenX | `LGR-LLM-Guided-Retrieval.pdf` | — | **Retrieve-and-aggregate**：LLM 在"目标细胞系已测药物"池内排序邻居，再用**固定均值聚合器**把邻居的实测 Δ 平均成预测。核心结论：**retrieval quality 而非预测器复杂度是 zero-shot 瓶颈** | **高**（方法论直接迁移） | 低 | ❌（Tahoe-100M 药物） |
| **Stable-Shift** (Dip & Zhang) | ACM BCB 2026, arXiv 2606.24940 | `Stable-Shift.pdf` | `PerturbGraph-StableShift/` | **仅用训练扰动**拟合低秩响应基 B（SVD），把未见基因的生物学上下文（STRING + Node2Vec 结构 + 对照表达统计 + GO）**映射到基坐标**，再解码回全基因组 Δ | **高** | 低–中 | ✅含 Norman（0.940 cosine / 0.815 Spearman，vs MLP 0.922） |
| **PT-RAG** | ICLR 2026 Gen2 Workshop, arXiv 2603.07233 | `PT-RAG.pdf` | `PT-RAG/` | 两阶段 RAG：GenePT embedding 粗检索 K 个候选扰动 → **Gumbel-Softmax 可微检索**，以细胞状态+输入扰动为条件自适应精炼，检索目标与生成**端到端联合优化** | 中–高 | 中 | ❌（Replogle-Nadig，超越 STATE） |
| **PerturbMap** | 2026 arXiv 2607.28090 | `PerturbMap.pdf` | — | 受体上下文缺失的效应 = **受体局部低秩基** + 把同一扰动在源上下文的实测响应经 **source→recipient ridge expert 传输**的加权提议（权重由验证锚点上的路径可靠性决定） | 中 | 中 | ❌（Perturb-CITE-seq） |
| **PerturbQA / Summer** (Genentech) | ICLR 2025, arXiv 2502.21290 | `PerturbQA-Summer.pdf` | `PerturbQA/` | **SUMMarize-retrievE-answeR**：领域知识 LLM 框架，检索 + 摘要做未见扰动的差异表达与方向预测；基准显示现有方法在 unseen perturbation 上表现很差 | 中 | 中 | ❌（Replogle，PerturbQA 基准） |
| **GeneSpeak-FP** | 2026 arXiv 2607.17671 | `GeneSpeak-FP.pdf` | — | 从观测到的细胞级扰动签名做**靶点/化合物检索**（逆向检索） | 低–中 | 低 | ❌ |

### 1.2 掩码 / 去噪 / 元学习式训练（方向 2）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 0-seen 价值 | 落地难度 | Norman2019 结果 |
|---|---|---|---|---|---|---|---|
| **MapPFN** (TU Berlin/BIFOLD) | 2026 arXiv 2601.21092 | `MapPFN.pdf` | `MapPFN/` | **Prior-data fitted network（PFN）**在**合成的、含因果干预的生物先验**上预训练，把"一串实验"**上下文学习（in-context）**映射到扰动后分布；**推理时无需梯度更新**即可适配新数据集与任意基因集 | **中–高**（真正解耦预训练与稀缺湿实验数据） | 中–高 | ❌ |
| **PerturbPFN** | ICML 2026 FMSD Workshop, arXiv 2607.23447 | `PerturbPFN.pdf` | — | PFN 风格摊销模型 + **分层合成结构先验**：推断隐系统图、稀疏干预靶点与强度，再经 SCM 解码器传播；**完全在合成 episode 上训练**，暴露可解释中间量 | 中 | 中–高 | ❌（化学扰动为主） |
| **DINOcell** (Arsenal Biosciences) | bioRxiv 2025.12.16.694747 | `DINOcell.pdf` | — | 把 **self-distillation（DINO 式）** 弱监督适配到单细胞转录组，学可泛化的扰动效应表示；论文报告能预测**组合扰动的非加性效应** | 中 | 中 | ❌（自建数据，含组合非加性） |
| **CITE-VAE** | SIGKDD 2026 AI4Science, arXiv 2605.25581 | `CITE-VAE.pdf` | — | **隐动态因果生成模型**：联合建模隐细胞程序、扰动条件化机制与时间演化，并给出可辨识性分析（隐因果变量可恢复到等价类） | 中（理论优雅，需时序数据） | 高 | ❌（Causal-3DIdent + CRISPR） |
| **PRESCRIBE** (SJTU/Westlake/HKUST-GZ) | **NeurIPS 2025**, arXiv 2510.07964 | `PRESCRIBE.pdf` | — | 多元**深度证据回归（deep evidential regression）**，联合度量两类不确定性：**epistemic**（目标基因与训练基因的相似度）与 **aleatoric**（训练数据质量）。输出**与经验精度强相关的置信分数**，可过滤不可信预测，精度稳定提升 >3% | **中–高**（不是新架构，而是给 0-seen 加"可靠性门控"/选择性预测） | 低（可作 PRIME-F 的输出头） | ❌（但任务定义即"perturb a gene unseen in training"） |
| **scBIG** | 2026 arXiv 2602.04901 | `scBIG.pdf` | `scBIG/` | **模块归纳（module-inductive）**：用 Gene-Relation Clustering 从数据中**归纳协同基因程序**，Gene-Cluster-Aware Encoder 建模程序间交互，结构感知对齐目标保持模块协同，再用条件 flow matching 做预测。**unseen 与组合设置上平均提升 6.7%** | 高（"从数据学程序"而非依赖静态图，正对 §2.3 的病因） | 中 | ❌（多基准，含 unseen + combinatorial） |
| **C3TL** | 2026 arXiv 2603.13051 | `C3TL.pdf` / `CausalCellularContextTransfer.pdf` | — | 轻量框架，利用干预的**结构化不变性/归纳偏置**，仅需广泛可得的 bulk 分子数据即可泛化到新上下文；与 SOTA 基座模型竞争但模型/数据/时间成本低得多 | 中 | 低–中 | ❌ |

### 1.3 低秩响应程序分解（方向 3）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 0-seen 价值 | 落地难度 | Norman2019 结果 |
|---|---|---|---|---|---|---|---|
| **ResponseDecomposition** (Molina & Zhang, AITHYRA) | bioRxiv 2026.07.24.740459 | `ResponseDecomposition.pdf` | `perturbation-decomposition/` | 把响应**正交分解**为 global / cell-line / perturbation-specific / cell-line×perturbation 四分量（噪声校正）。**global 分量低维、可由对照表达推断**；perturbation-specific 分量高维、**必须靠"生物先验对齐到响应几何"才能预测**。用 gene coessentiality 先验 + 简单 Ridge/MLP 即超越 SOTA | **极高** | **低**（Ridge + DepMap PCA 就能跑） | ✅**自定义split，但含 Norman 双基因按 unseen 基因数分层**——与本项目 0-seen 场景直接对应 |
| **COMPASS** (Duke) | bioRxiv 2026.08.03.742643 | `COMPASS.pdf` | — | 2270 个 CRISPRi 扰动 × 6 细胞系：响应在"贴近均值↔靶向特异"连续谱上分布，**该位置跨细胞系保守（Kendall W=0.59）且可由 STRING PPI embedding 预测（R²=0.35）**。把响应拆成 shared + gene-specific 分别估计 | **高** | 低–中 | ❌（Replogle 6 细胞系；但胜 scGPT/CPA/GEARS/State） |
| **SLIM** (Rasmussen Lab) | bioRxiv 2026.08.07.743481 | `SLIM.pdf` | `SLIM/` | `Y = G @ W @ P.T + b`：G=训练集 PCA 低秩基因基，**P=STRING 网络 node2vec 64 维嵌入**，W 用**闭式 Ridge** 解出。**仅 640 个可训练参数，CPU 10 秒拟合**。群体重建用"检索训练细胞 + 重标定到预测均值" | **极高** | **极低**（仓库已附带 `data/gene_string_embeddings.v0.3.h5`，全基因 64 维） | ✅**同一数据同一 split 定义**：Norman `combo_seen1` 0.669 / `combo_seen2` 0.770（超 GEARS 0.602/0.632）；代码支持 `combo_seen0`/`unseen_single` 评估 |
| **SENA-discrepancy-VAE** | ICLR 2025, arXiv 2506.12439 | `SENA-discrepancy-VAE.pdf` | — | 在 **pathway 空间**做因果表示学习：每个隐因子可解释为（学习到的）生物过程活性的线性组合，从而预测**未见干预组合** | 中–高 | 中–高 | ❌ |
| **SAMS-VAE** (insitro) | NeurIPS 2023 | `SAMS-VAE.pdf` | `sams-vae/` | 把扰动效应分解为**稀疏可加"机制位移"**（每基因/机制一个向量），组合效应 = 位移叠加，外推到未见组合 | 中（0-seen 基因需先有该基因位移） | 中 | ✅自定义 OOD 组合 split |
| **ProjectionBasis** (Bianco, Altos Labs) | bioRxiv 2026.07.07.737004 | `ProjectionBasis.pdf` | — | **信息论上限**：对任意正交投影基 Φ，预测与真值的平方相关 **r² ≤ VE**（基解释的方差）。基因网络**低通特征基仅捕捉 10–12%** 药物响应方差；**graph wavelets（访问全图谱含高频）恢复 ~88%**。**CRISPRa 遗传扰动上网络基反而全面胜过 PCA** | **极高（诊断价值）** | 低（改造现有基） | ❌（sciPlex3 / LINCS / CRISPRa） |

### 1.4 基因功能先验迁移（方向 4）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 0-seen 价值 | 落地难度 | Norman2019 结果 |
|---|---|---|---|---|---|---|---|
| **GeneGeoFlow** (ECNU) | 2026 arXiv 2608.06824 | `GeneGeoFlow.pdf` | — | **直接批评"同一张图既做表示又做交互传播"**。从 GO + 对照共表达图取**多尺度谱坐标**（归一化 Laplacian，丢首模态后取 32 个特征对，分低/高频块 + SignNet 编码），用**扰动条件化的 Spectral Scale Router + Graph Source Router（逐基因 sigmoid 门控）**得到干预特异的 gene geometry，去**条件化一个 control-anchored 残差流**——**不做显式图传播** | **极高** | 中（PRIME-F 已有注意力门控，可直接改造） | ✅**Norman strict holdout（移除基因及其全部条件）**：gene geometry 把 5 折 Pearson Δ 从 **0.1450 → 0.8153**；Norman additive 0.8979 |
| **CisTransCell** | 2026 arXiv 2606.13713 | `CisTransCell.pdf` | — | 每个基因加两个互补先验：**调控序列先验**（"基因如何被调控"）+ **编码序列先验**（"基因产物做什么"），与细胞表达态融合，把扰动响应建模为"基因功能→调控控制→下游转录变化"级联 | 高（编码序列先验=ESM 类） | 中 | ❌（多个 benchmark） |
| **STRAND** | 2026 arXiv 2602.10156 | `STRAND.pdf` | — | **序列条件化最优传输**：同一基因不同 sgRNA/位点（不同 TSS、调控元件）产生不同响应；用基因组序列（而非基因身份）作为条件 | 中（基因级粒度更细） | 中 | ❌ |
| **GeneticCAL** | 2026 arXiv 2603.20955 | `GeneticCAL.pdf` | `GeneticCAL/` | 对比学习从 **PPI 结构**中恢复**功能基因关联**（"Beyond expression similarity"）——直接为未见基因学一个功能相似度度量 | 中–高 | 中 | ❌ |
| **TranScouter** (Notre Dame) | bioRxiv 2026.07.30.741892 | `TranScouter.pdf` | — | 轻量 encoder-decoder：扰动基因用 **LLM 生成的文本摘要嵌入**表示，生物条件用目标条件对照细胞的转录组表示；系统研究 seen/unseen 扰动两种跨条件场景 | 中 | 低 | ❌ |
| **PertAdapt** | Bioinformatics 2026 (btag307) | — | `PertAdapt/` | 单细胞基础模型的**条件敏感适配**，解锁 unseen 基因扰动预测 | 中 | 中 | ✅（Norman/Replogle，见前轮调研） |
| **ZeroShot-FM-Finetuning** | arXiv 2024 2412.13478 | `ZeroShot-FM-Finetuning.pdf` | — | 高效微调单细胞基座模型实现 **zero-shot 分子扰动预测** | 中 | 中 | ❌ |
| **TabularFM-Perturbation** | bioRxiv 2026.06.28.735106 | `TabularFM-Perturbation.pdf` | — | 表格基座模型在跨生物尺度的扰动预测上具竞争力 | 低–中 | 低 | ❌ |

### 1.5 组合扰动非加性 / epistasis 建模（方向 5）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 0-seen 价值 | 落地难度 | Norman2019 结果 |
|---|---|---|---|---|---|---|---|
| **DINOcell** | bioRxiv 2025.12.16.694747 | `DINOcell.pdf` | — | 见 §1.2；论文明确报告能捕捉**组合扰动的非加性效应**（对比 additive baseline） | 中 | 中 | ❌ |
| **NAIAD** | arXiv 2024 2411.12010 | `NAIAD.pdf` | — | **主动学习**在组合扰动空间中高效发现最优基因组合（而非直接提升 0-seen 预测，但提供交互建模思路） | 低–中 | 中 | ❌ |
| **SCALE** | 2026 arXiv 2603.17380 | `SCALE.pdf` | — | 可扩展的**条件 atlas 级端点传输**（endpoint transport）做虚拟细胞扰动预测 | 中 | 中 | 待核 |
| **Conditional Monge Gap** | Nature Machine Intelligence 2026 | — | `conditional-monge-gap/` | 条件 Monge gap 使单细胞扰动建模可泛化（OT 视角的组合外推） | 中 | 中 | 待核 |
| **SENA-discrepancy-VAE** | ICLR 2025 | `SENA-discrepancy-VAE.pdf` | — | 专门评测**未见干预组合**；可解释隐因子 = 生物过程活性线性组合 | 中–高 | 中–高 | ❌ |
| **PRESCRIBE** | NeurIPS 2025 | `PRESCRIBE.pdf` | — | 证据回归输出**置信分数**，用于 0-seen 预测的可靠性过滤（选择性预测） | 中–高 | 低 | ❌ |
| **CITE-VAE / PerturbPFN** | 见上 | 同上 | — | 因果/SCM 视角的干预组合外推 | 中 | 高 | ❌ |

### 1.6 评测审计与方法学（**强烈建议先读**）

| 方法名 | 年份/venue | PDF | 代码 | 核心机制 | 对 0-seen 的价值 | 落地难度 | Norman2019 |
|---|---|---|---|---|---|---|---|
| **Ahlmann-Eltze et al.** | Nature Methods 2025, 22(8):1657 | `AhlmannEltze-LinearBaselines.pdf` | — | 系统基准：**5 个基座模型 + 2 个深度架构在 unseen-perturbation 预测上都不稳定超过线性基线**；held-out 扰动时深度模型常常打不过"预测训练均值"。**perturbation-context PCA 的双线性模型可匹敌/超过深度方法** | **极高（定基线）** | 低 | ✅Adamson/Norman/Replogle |
| **Diversity by Design** | arXiv 2025 2506.22641 | `DiversityByDesign.pdf` | — | **指标伪影**：control-referenced delta 与未加权误差指标在对照有偏或信号稀疏时**奖励 mode collapse**；提出 DEG 加权 **WMSE / R²_w(Δ)** 及正负性能基线；用 WMSE 当损失可减轻塌缩 | **极高**（−0.027 可能部分是指标伪影） | 低 | ❌（Replogle22 unseen gene） |
| **Wei et al.**（Nat Methods benchmark） | Nature Methods 2025 | `Wei-NatMethods-Benchmark.pdf` | — | 可泛化扰动响应预测算法的大规模基准：基座模型在微调数据有限时常常不如简单基线；**含先验知识的模型稳定优于仅用转录组 embedding 的模型** | 高 | 低 | ✅多数据集 |
| **ResponseMagnitude-HeldOut** | arXiv 2608.00152 (v3 改题) | `ResponseMagnitude-HeldOut.pdf` | — | **锁定式（pre-registered）评测审计**：冻结表示在域内有信息量（ΔR²=+0.1645），**零样本跨屏迁移失败（ρ=−0.139/−0.267）**；VCC 端点与**采样深度**强纠缠（仅细胞数 R²=+0.4325 > 4 个 magnitude 标量 R²=+0.2589） | 高（警示陷阱） | 低 | ❌（VCC / Replogle） |
| **SpuriousCorrelation** | bioRxiv 2026.05.07.723486 | `SpuriousCorrelation.pdf` | — | **伪相关抬高单细胞扰动预测性能** | 高（警示） | 低 | 待核 |
| **scArchon** | Genome Biology 2026 | — | `scArchon/` | 可扩展的单细胞扰动模型基准框架 | 中 | 低 | 待核 |
| **PerturbQA** | ICLR 2025 | `PerturbQA-Summer.pdf` | `PerturbQA/` | 结构化推理基准：未见扰动的差异表达与**方向变化**预测、基因集富集 | 中 | 低 | ❌（Replogle） |
| **Benchmark-PCA-vs-FM** | NeurIPS 2024 AIDrugX | `Benchmark-PCA-vs-FM.pdf` | — | 生物学动机的评测框架：**scVI 与 PCA 在理解生物扰动上远优于现有基座模型** | 高 | 低 | ✅多数据集 |

### 1.7 其他已归档的相关方法（前轮调研 + 本轮补充）

| 方法名 | 年份/venue | PDF | 代码 | 备注 |
|---|---|---|---|---|
| PerturbNet | Mol Syst Biol 2025 | `PerturbNet.pdf` | `PerturbNet/` | ESM 蛋白嵌入支撑未见基因；有 Norman 结果（自定义 split，分布级指标） |
| CellFlow | bioRxiv 2025 | `CellFlow.pdf` | `CellFlow/` | flow matching + 可加性条件嵌入；无 Norman |
| TxPert | Nat Biotechnol 2026 | `TxPert.pdf` | `TxPert/` | 多知识图谱 GNN（STRING+GO），unseen 单基因 SOTA；**RL-kNN 论文的主要对照** |
| scPRAM | Bioinformatics 2024 | `scPRAM_PMC_fulltext.html` | `scPRAM/` | 未见细胞类型，不支持组合 |
| State | Cell 2026 | `STATE.pdf` | `state/` | Arc Institute；被 COMPASS/ResponseDecomposition 用作对照（在 unseen 上表现差） |
| Prophetic | bioRxiv 2025 | — | `prophet/` | Theis lab，可扩展通用细胞表型预测 |
| MEGA-ODE | bioRxiv 2026 | — | `MEGA-ODE/` | 稀疏 omics 上的连续扰动动力学 |
| PopPert / D2R2 / OCOO-T | 2026 arXiv | `PopPert.pdf` / `D2R2.pdf` / `OCOO-T.pdf` | — | 群体级联合分布 / 离散扩散+调控强化 / 简单可扩展虚拟细胞 |
| DR-GEM | bioRxiv 2025 | `DR-GEM-selfsupervised.pdf` | — | 自监督鲁棒单细胞 embedding（早期误标为 NatMethods benchmark，已更正） |

---

## 2. 为什么 PRIME-F 的图方案全部失败：三条独立证据

这是本轮调研**最有价值的发现**——三个独立团队从不同角度给出了同一个结论。

### 2.1 信息论上限：扩散是低通算子，天花板只有 10–12%

**ProjectionBasis (Altos Labs)** 证明：对任意正交投影基 Φ，预测与真值的平方相关 **r² ≤ VE**（该基解释的方差）。
实测：
- 基因关联网络的**特征基（低通）只捕捉 10–12%** 的药物响应方差 → **chance-level 预测**；
- PCA 捕捉 90–99%；
- **同一张图上构造的 graph wavelets 恢复 ~88%**——因为把药物信号定位在**低通特征基丢弃的高频模态**里；
- **CRISPRa 遗传扰动上排序反转：网络基全面胜过 PCA**。

> **对本项目的意义**：图扩散（heat-kernel / random-walk）在谱域上就是**低通滤波**。
> PRIME-F 试过的 **PPI 全图扩散、2 跳扩散、top-k STRING 稀疏扩散**，本质上都是对低频模态的重复加权，
> 高频结构信息被系统性地丢弃。这与其"无效"的实验结果完全一致。

### 2.2 实证：显式图传播无增益，条件化几何才有效

**GeneGeoFlow** 用**匹配对照**（graph-free / static-geometry / explicit-propagation）在 Norman 上实测：
> "**explicit graph propagation yields no stable gain**"（显式图传播没有稳定增益）
> "the dominant improvement arises from **perturbation-conditioned gene geometry**"（主导增益来自扰动条件化的基因几何）

在 **Norman strict holdout**（移除选定基因**及其所有条件**——即 0-seen）上：
**graph-free 0.1450 → gene geometry 0.8153**（5 折平均 Pearson Δ）。

### 2.3 生物学：原始相似度 ≠ 残差响应相似度

**ResponseDecomposition (AITHYRA)** 的机制分析（Fig. 2b）：
> "Raw DepMap similarity was positively associated with **full response** similarity but **not with template-removed
> residual** similarity, indicating that **raw coessentiality neighborhoods do not define residual response
> neighborhoods**."

> **对本项目的意义**：GO-Jaccard 无残差聚合之所以有效（0.067→0.142），正是因为它聚合的是**响应**；
> 而所有"图传播 embedding"之所以无效，是因为它们传播的是**相似度**，而相似度与"残差响应几何"并不对应。
> **图必须被"对齐"到响应空间**才有预测力。

---

## 3. 直接对照实验：AITHYRA 在 Norman 上复现了本项目的问题

**这是全篇与本项目最贴合的一段结果**（`ResponseDecomposition.pdf`, Fig. 2c）：

> "Using the **Norman dataset**, our benchmark showed that MORPH matched additive baselines when **both constituent
> genes had been seen** as single perturbations during training, but this advantage **diminished when one gene was
> unseen and reversed when both were unseen**, with MORPH **underperforming simpler models**.
> In this setting of **combination of unseen perturbations**, **Ridge and MLP models trained on double perturbations
> retained predictive signal from pairwise DepMap features**, indicating that MORPH relies on measured single-gene
> effects, whereas **response-aligned coessentiality maps generalize more effectively to novel gene pairs**."

配套的可实现细节：
- **可学习信号是低秩的**：DepMap PCA 投影上做 rank ablation，Ridge/MLP 性能在 **20–50 个主成分**处饱和
  （`perturbation-decomposition/models/ridge.py` 默认 `n_pca=50, alpha=10`）。
- **复杂度反而有害**：把同样的 response-aligned readout 接到 MORPH 的中间表示上，
  **"the raw DepMap profile was the most predictive representation in every cell line"**；
  MORPH 的 perturbation encoder **降低**了可恢复信号，后续 integration/attention 层**没有改善对齐**。
- 仓库 `ref-code/perturbation-decomposition/benchmarks/norman_doubles.py` **直接实现了该基准**：
  用 DepMap pair 特征预测双基因响应，并**按 unseen 基因数分层（0/2, 1/2, 2/2）**——与本项目 0-seen 定义一致。

---

## 4. ⭐ 最值得尝试的 3 个机制

### ⭐ 机制 1：知识图谱检索式响应迁移（KG-retrieval Δ-transfer）

**一句话**：未见基因没有自己的测量响应，但它有**被测过的邻居**；用邻居的实测 Δ 加权平均，直接补上非零信号。

**为什么它最可能救 0-seen**：
1. **它绕开了问题本身**。−0.027 的本质是"模型对未见基因无话可说"；检索**保证**给出一个生物学上有依据的
   非零估计，而不是让网络去外推一个它从未见过的 embedding 区域。
2. **有直接 SOTA 级证据**。KG-Reasoning-LLM 的 graph neighbour predictor（就是"邻居已测 Δ 的均值"）
   在 Replogle 4 细胞系的 unseen-perturbation OOD 上**击败 GEARS、scLAMBDA、LangPert，仅次 TxPert**；
   **60% 的基因上该预测已接近实验可重复性上限**。LGR 独立得出"**retrieval quality 才是 zero-shot 瓶颈**"。
3. **与 PRIME-F 已试方案的差别是本质性的**：此前所有尝试都在传播 **embedding/相似度**；
   本机制聚合的是**已测 Δ 响应**。§2.3 的机制分析说明这正是成败分界。
4. **对 GO-Jaccard 已有正收益的延续**：GO-Jaccard 无残差聚合 0.067→0.142 说明"聚合响应"方向是对的；
   本机制把聚合**从 Jaccard 等权升级为 STRING 边权 top-k**，并按 KG-Reasoning-LLM 的做法**截断到 ≤20 邻居**
   （他们发现邻域过大反而引入低预测力基因）。

**实现要点**：
```
# 1) 邻居集合（每个未见基因 g）
N(g) = STRING 中与 g 相连且【在训练集中被单独扰动过】的基因
若 |N(g)| > k: 按边权降序截断（k = 10~20；论文用 20）
若 N(g) 为空: 回退到训练集全局平均 Δ（或 GO-Jaccard 聚合）

# 2) 单基因估计（伪 bulk Δ 空间，非 embedding 空间）
Δ̂(g) = Σ_{i∈N(g)} w_i · Δ_measured(i) / Σ_{i∈N(g)} w_i     # w_i = STRING combined_score

# 3) 组合估计（0-seen: g1, g2 都未见）
Δ̂(g1+g2) = Δ̂(g1) + Δ̂(g2) + Δ̂_interaction
#   交互项三种由简到繁的选择：
#   (a) 0（纯加性）——Ahlmann-Eltze/SLIM 表明加性基线极强，先跑这个
#   (b) 训练集中"邻居对"的交互残差加权平均：interaction(i,j) = Δ(i+j) - Δ(i) - Δ(j)
#   (c) 交给 PRIME-F 现有交互融合模块，但把输入换成检索特征

# 4) 与 PRIME-F 融合：门控而非替换
#    用基因嵌入的 OOD 分数（如到训练基因嵌入集合的 kNN 距离）控制门控强度 α：
#      α→1 时用检索结果，α→0 时用现有 head
#    Δ̂_final = α · Δ̂_retrieval + (1-α) · Δ̂_PRIME-F
```

**必须做的消融**（判断到底哪一步在起作用）：
`等权均值` → `STRING 边权加权` → `top-k 截断` → `+交互项(a/b/c)` → `+门控融合`。

**风险**：性能与扰动 **Δ 幅度正相关**（幅度小/更"接近对照"的基因天然难预测，KG-Reasoning-LLM Fig. 4ii）。
建议按 Δ 幅度分层报告，避免被少数高幅度基因拉高均值。

---

### ⭐ 机制 2：响应分解 + 先验对齐的低秩映射（低秩基 + coessentiality/STRING 描述符）

**一句话**：不要直接回归 20k 维 Δ；先把训练响应压成 K≈20–50 维的响应程序基，
再学一个**简单 Ridge/MLP** 把"对每个基因都有定义的生物学描述符"映射到基坐标。

**为什么它可能救 0-seen**：
1. **有本项目场景的直接对照实验**：AITHYRA 在 Norman 上按单基因暴露度分层，
   发现"**两基因都未见**"时，**响应对齐的 coessentiality Ridge/MLP 保留预测信号，而 SOTA 的 MORPH 反而退化**（§3）。
2. **目标变简单**：从 20k 维回归降到 20–50 维系数回归，样本效率大幅提升——这正是 0-seen 的瓶颈。
3. **先验对未见基因天然有定义**：DepMap coessentiality / STRING node2vec 对**任何**基因都存在，
   不依赖该基因是否在训练集中被扰动过（与 learned perturbation token 的本质区别）。
4. **有同数据同 split 的强基线背书**：SLIM 用 `Y = G @ W @ P.T + b`（STRING 64 维嵌入 + 闭式 Ridge，
   **640 参数**）在 Norman `combo_seen1/2` 上拿到 **0.669 / 0.770**，**超过 GEARS 的 0.602 / 0.632**。

**关键的两个"必须"（否则会重蹈"响应对齐头无效"的覆辙）**：
- **必须预测 template-removed 残差，而不是全响应**。global/cell-line 模板分量强且易学（r=0.62–0.75），
  会掩盖 perturbation-specific 分量（r 仅 0.20–0.26）。**分开报告 template 与 template-removed 两个 corr**。
- **必须做"响应对齐"**：原始 coessentiality 相似度**与残差响应不相关**（§2.3）。
  对齐 = 用**训练集响应**去监督这个映射（Ridge/MLP 直接学 DepMap→Δ 的算子），
  而不是把 coessentiality 当作固定的图去做聚合。

**实现要点**：
```python
# 1) 目标：伪 bulk Δ，且去掉模板
D = pseudobulk_delta(train_conditions)          # (n_cond, n_genes)
D_res = D - D.mean(0, keepdim=True) - cell_line_template   # template-removed 残差

# 2) 仅用训练扰动拟合响应基
U, S, Vt = svd(D_res, k=K)                      # K ≈ 20~50（rank ablation 显示此处饱和）
B = Vt[:K]                                      # (K, n_genes)  响应程序基

# 3) 基因描述符（对未见基因也有定义）
x_g = concat([
    PCA(DepMap_coessentiality[g], 20~50),       # 功能依赖
    STRING_node2vec[g],                         # 64 维，SLIM 仓库已附带全部基因
    GO_membership_embedding[g],                 # GO 成员（Stable-Shift 用法）
    control_expr_stats[g],                      # 对照均值/方差/检出率（不是扰动后！）
])

# 4) 简单映射（先 Ridge，再 MLP；复杂度不要加）
c_g = Ridge(alpha≈10).fit(x_g, D_res @ B.T)     # 响应对齐

# 5) 组合：pairwise 特征（ResponseDecomposition 证明 DepMap pair 特征保留信号）
x_pair = concat([x_g1, x_g2, x_g1 * x_g2, |x_g1 - x_g2|])
Δ̂ = (c_pair @ B) + template

# 6) SLIM 式最简版（强烈建议先跑，作为 sanity baseline）
Δ̂_combo = G @ W @ ((p_g1 + p_g2) / 2).T + b     # G=PCA 基, W=闭式 Ridge, p=STRING 64 维
```

**风险**：低秩基的**表达能力上限**——若 0-seen 的响应方向落在基张成空间之外，任何 K 都救不了。
用 ProjectionBasis 的 **VE** 指标自查：`VE(K) = 前 K 个奇异值平方和 / 总方差`，并注意 **r² ≤ VE**。
先确认 VE(K=50) 有多高，再决定是否投入。

---

### ⭐ 机制 3：扰动条件化的多尺度谱几何（条件化，而非传播）+ 复用现有门控

**一句话**：把图从"信号传播管道"降级为"**逐基因的结构坐标**"，并且**同时保留低频和高频模态**，
用**扰动条件化的门控**选择模态与图源；图只作为残差头的条件输入，不在边上传播。

**为什么它可能救 0-seen**：
1. **它精确诊断了 PRIME-F 的病因**：所有失败尝试都是低通扩散算子，而 ProjectionBasis 证明低通基只保留
   10–12% 方差（§2.1）。GeneGeoFlow 在匹配对照下实测"显式传播无稳定增益"（§2.2）。
2. **有 Norman strict holdout 的强结果**（移除基因及其所有条件）：**0.1450 → 0.8153**。
3. **PRIME-F 已有注意力门控**——这正是 GeneGeoFlow 的 Spectral Scale Router / Graph Source Router 的同构组件，
   **改造而非重建**，工程成本最低。
4. **对 0-seen 尤其合理**：未见基因的 embedding 不可靠，但它的**谱坐标**（在图中的多尺度结构位置）
   是完全由拓扑决定的、对任何基因都可计算——这正是 SLIM/Stable-Shift 用 Node2Vec/图结构成功的同源逻辑。

**实现要点**：
```python
# 1) 多尺度谱坐标（对 GO 图 与 对照共表达图 各做一次）
L = I - D^{-1/2} W D^{-1/2}                     # 归一化 Laplacian（对称）
lam, U = eigh(L);  Phi = D^{-1/2} U             # 度归一化基因坐标
# 丢弃第 0 个平凡模态，取其后 32 个特征对
b_lo = SignNet(Phi[:, 1:17],  lam[1:17])        # 低频块：粗粒度图组织
b_hi = SignNet(Phi[:, 17:33], lam[17:33])       # 高频块：精细结构（关键！扩散丢的就是这块）

# 2) 扰动条件化门控（复用 PRIME-F 的 attention gating 结构）
e_p = mean_g(phi_geo(b_g))                      # 目标基因集的几何嵌入
alpha_scale = sigmoid(f_scale([b_lo, b_hi, e_p]))     # Spectral Scale Router
alpha_src   = sigmoid(f_src([b_GO,   b_CE, e_p]))     # Graph Source Router
Z_p = alpha_src * (alpha_scale * b_lo + (1-alpha_scale) * b_hi)   # 逐基因 geometry

# 3) 关键：用 geometry 去"条件化"，不要在图上传播
#    ❌ 不要: H = sigma(A_hat @ H @ W)   ← 这就是低通扩散，PRIME-F 已证无效
#    ✅ 要:   残差头接受 [control_anchor, Z_p, e_p] 作为条件
Delta_hat = ResidualHead(control_anchor, Z_p, e_p)

# 4) 训练目标：Delta-correlation（对齐条件级响应方向）
loss = MSE(Delta_hat, Delta) - lambda * corr(Delta_hat, Delta)
```

**注意**：GeneGeoFlow 的 0.8153 与 0.1450 是**其自报口径**（pseudobulk Pearson Δ，5 折），
**不等于** Systema corr；其"graph-free 0.1450"与本项目 0-seen −0.027 数量级接近，可作参考但不可直接对比。
落地时应**先复现 graph-free 基线**，确认口径一致后再引入 geometry。

---

### 补充建议（成本极低，建议**先做**）：0-seen 指标审计

在投入上述任一机制前，花半天确认 **−0.027 有多少是真实信号缺失、多少是指标伪影**。三条已知陷阱：

1. **模板 vs 残差**（ResponseDecomposition）：分别报告 template 相关与 template-removed 相关。
   若 template 相关很高而残差为负，说明模型只学到了细胞系模板。
2. **Mode collapse / 未加权误差奖励塌缩**（Diversity by Design）：改用 **DEG 加权 WMSE / R²_w(Δ)** 复核；
   若模型输出接近常数，Pearson 在低方差条件下会剧烈震荡出负值。
3. **伪相关**（SpuriousCorrelation / ResponseMagnitude-HeldOut）：检查 0-seen 组的**细胞数**、
   批次、Δ 幅度是否与训练组系统性不同（VCC 端点仅凭细胞数就能拿到 R²=0.4325）。

---

## 5. 建议执行顺序（按性价比排序）

| 顺序 | 动作 | 预期 | 成本 |
|---|---|---|---|
| 0 | 0-seen 指标审计（模板/残差分离、DEG 加权指标、细胞数检查） | 确认 −0.027 的性质 | 0.5 天 |
| 1 | **机制 1**：KG-retrieval Δ-transfer（等权 → STRING 加权 → top-k → 交互项 → 门控） | 最大概率把 0-seen 拉正 | 1–2 天 |
| 2 | **机制 2 最简版**：SLIM 式 `G@W@P.T+b` 跑 Norman `combo_seen0`（仓库自带 STRING 嵌入） | 得到同口径强基线 | 0.5 天 |
| 3 | **机制 2 完整版**：响应基 + template-removed + DepMap coessentiality 对齐 Ridge/MLP | 已知在"双未见"场景胜过 SOTA | 2–3 天 |
| 4 | **机制 3**：多尺度谱几何 + 扰动条件化门控（复用现有 gate），去掉所有传播算子 | 诊断性验证 + 上界提升 | 3–5 天 |
| 5 | 可选：MapPFN / PerturbPFN 式合成先验 PFN 预训练；DINOcell 式自蒸馏 | 长线 | 1–2 周 |

**立即可复用的现成资产**：
- `ref-code/SLIM/data/gene_string_embeddings.v0.3.h5` — **全基因 64 维 STRING node2vec 嵌入**（19 MB，直接可用）
- `ref-code/SLIM/data/norman_{test,val}_genes.json` — SLIM 的 Norman split 基因表
- `ref-code/SLIM/scripts/models/run_linear_combo.py` — 已支持 `combo_seen0` 评估
- `ref-code/perturbation-decomposition/benchmarks/norman_doubles.py` — **按 unseen 基因数 0/2、1/2、2/2 分层的 Norman 双基因基准**
- `ref-code/perturbation-decomposition/models/ridge.py` — 响应对齐 Ridge/MLP（`n_pca=50, alpha=10`）

---

## 6. 归档清单

### 6.1 论文 PDF（`ref-papers/`，44 个 PDF + 1 HTML）

**新增（本轮 41 个）**：
`KG-Reasoning-LLM-Predictors` · `SLIM` · `ResponseDecomposition` · `COMPASS` · `ProjectionBasis` ·
`Stable-Shift` · `GeneGeoFlow` · `LGR-LLM-Guided-Retrieval` · `PT-RAG` · `PerturbMap` · `PerturbQA-Summer` ·
`GeneSpeak-FP` · `MapPFN` · `PerturbPFN` · `DINOcell` · `CITE-VAE` · `C3TL` · `CausalCellularContextTransfer` ·
`SENA-discrepancy-VAE` · `CisTransCell` · `STRAND` · `GeneticCAL` · `TranScouter` · `ZeroShot-FM-Finetuning` ·
`TabularFM-Perturbation` · `NAIAD` · `SCALE` · `PopPert` · `D2R2` · `OCOO-T` · `AhlmannEltze-LinearBaselines` ·
`Wei-NatMethods-Benchmark` · `DiversityByDesign` · `ResponseMagnitude-HeldOut` · `SpuriousCorrelation` ·
`Benchmark-PCA-vs-FM` · `STATE` · `DR-GEM-selfsupervised` · `PRESCRIBE` · `scBIG` · `PerturbNet` · `CellFlow` · `TxPert` · `SAMS-VAE`

**已有（前轮）**：`PerturbNet` · `CellFlow` · `SAMS-VAE` · `TxPert` · `scPRAM_PMC_fulltext.html` · `BASELINE_RESEARCH.md`

**未能下载（bioRxiv 反爬 429 / 路径失效，非方法问题）**：
`ElucidatingDesignSpace` (2026.03.18.712807) · `ZeroShotFMBenchmark` (2026.06.18.733285) ·
`PrincipledEvaluation` (2026.07.23.740433) · `ReliablePerturbations` (2026.08.11.744177) ·
`BeyondExpression-DEClass` (2026.07.20.739620) · `PertSpectra` · `Conditional Monge Gap` (Nat MI 2026)

### 6.2 代码仓库（`ref-code/`，19 个）

**本轮新增（14 个，均以 `codeload.github.com` tarball 获取，非 git clone）**：

| 目录 | 来源 | 大小 | 备注 |
|---|---|---|---|
| `SLIM/` | RasmussenLab/SLIM | 20M | **含 STRING 嵌入 + Norman combo_seen0/1/2 脚本** |
| `perturbation-decomposition/` | xinyizhanglab/perturbation-decomposition | 680K | **Norman doubles 分层基准 + 响应对齐 Ridge** |
| `PerturbGraph-StableShift/` | Sajib-006/PerturbGraph | 244K | Stable-Shift |
| `PT-RAG/` | difra100/PT-RAG_ICLR | 11M | 可微检索 RAG |
| `scBIG/` | ttruan2426-dot/scBIG | 3.6M | 模块归纳 + flow matching |
| `MapPFN/` | marvinsxtr/MapPFN | 1.2M | PFN 上下文学习 |
| `PerturbQA/` | genentech/PerturbQA | 44M | Genentech 基准 |
| `scArchon/` | hdsu-bioquant/scArchon | 26M | Genome Biology 2026 基准 |
| `state/` | ArcInstitute/state | 6.4M | Cell 2026 |
| `conditional-monge-gap/` | AI4SCR/conditional-monge-gap | 33M | Nat MI 2026 |
| `MEGA-ODE/` | Candlelight-XYJ/MEGA-ODE | 31M | 连续扰动动力学 |
| `GeneticCAL/` | EridosAI/GeneticCAL | 20M | PPI→功能关联对比学习 |
| `prophet/` | theislab/prophet | 8.5M | Theis lab |
| `PertAdapt/` | BaiDing1234/PertAdapt | 13M | Bioinformatics 2026（上轮候选） |

**已有（前轮）**：`CellFlow/` · `PerturbNet/` · `TxPert/` · `sams-vae/` · `scPRAM/`

> **环境说明**：本沙箱内 `github.com:443` 不可达（`git clone` 超时），但 `codeload.github.com` 与
> `api.github.com` 正常，故全部仓库通过 **tarball 解包**获取（已写入各目录 `.SOURCE_REPO` 记录仓库@分支），
> **无 `.git` 历史**。未安装任何依赖，未运行任何训练/实验。

---

## 7. 引用与链接

- [KG-Reasoning-LLM (arXiv 2606.08816)](https://arxiv.org/abs/2606.08816) — Valence Labs/Recursion
- [SLIM (bioRxiv 2026.08.07.743481)](https://doi.org/10.64898/2026.08.07.743481) — [code](https://github.com/RasmussenLab/SLIM)
- [ResponseDecomposition (bioRxiv 2026.07.24.740459)](https://www.biorxiv.org/content/10.64898/2026.07.24.740459v1.full) — [code](https://github.com/xinyizhanglab/perturbation-decomposition)
- [COMPASS (bioRxiv 2026.08.03.742643)](https://doi.org/10.64898/2026.08.03.742643)
- [ProjectionBasis (bioRxiv 2026.07.07.737004)](https://doi.org/10.64898/2026.07.07.737004)
- [Stable-Shift (arXiv 2606.24940)](https://arxiv.org/abs/2606.24940) — [code](https://github.com/Sajib-006/PerturbGraph)
- [GeneGeoFlow (arXiv 2608.06824)](https://arxiv.org/abs/2608.06824)
- [LGR (arXiv 2608.01734)](https://arxiv.org/abs/2608.01734)
- [PT-RAG (arXiv 2603.07233)](https://arxiv.org/abs/2603.07233) — [code](https://github.com/difra100/PT-RAG_ICLR)
- [PerturbMap (arXiv 2607.28090)](https://arxiv.org/abs/2607.28090)
- [MapPFN (arXiv 2601.21092)](https://arxiv.org/abs/2601.21092) — [code](https://marvinsxtr.github.io/MapPFN)
- [PerturbPFN (arXiv 2607.23447)](https://arxiv.org/abs/2607.23447)
- [DINOcell (bioRxiv 2025.12.16.694747)](https://www.biorxiv.org/content/10.64898/2025.12.16.694747v1.full)
- [Ahlmann-Eltze et al., Nat Methods 2025](https://www.nature.com/articles/s41592-025-02772-6)
- [Wei et al., Nat Methods 2025 benchmark](https://www.nature.com/articles/s41592-025-02980-0)
- [Diversity by Design (arXiv 2506.22641)](https://arxiv.org/abs/2506.22641)
- [ResponseMagnitude-HeldOut (arXiv 2608.00152)](https://arxiv.org/abs/2608.00152)
- [CisTransCell (arXiv 2606.13713)](https://arxiv.org/abs/2606.13713)
- [SENA-discrepancy-VAE (ICLR 2025, arXiv 2506.12439)](https://arxiv.org/abs/2506.12439)
- [PerturbQA/Summer (ICLR 2025, arXiv 2502.21290)](https://arxiv.org/abs/2502.21290) — [code](https://github.com/genentech/PerturbQA)
- [Awesome-Virtual-Cell（方法索引）](https://github.com/Boom5426/Awesome-Virtual-Cell)

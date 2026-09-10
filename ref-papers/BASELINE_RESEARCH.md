# PRIME-F 新增基线调研汇总（2023–2026）

> 调研目标：为 PRIME-F（组合基因扰动转录响应预测，主基准 Norman2019 + Systema 评估协议，
> 需 0-shot 支持"训练中未见的新基因 / 新组合"）挑选 3–5 个比现有基线（GEARS/CPA/scGPT/nonctl-mean/matching-mean）更强的近年方法。
>
> 调研日期：2026-09-08（沙箱内）。所有代码为 `git clone --depth 1`（浅克隆），未安装任何 pip 包、未运行训练/实验。

---

## 0. 结论摘要（TL;DR）

- **注意**：候选名单中的 "scPRAMS" **不存在**（Europe PMC / GitHub / PubMed 全文检索均为 0 命中）。
  最接近的实体是 **scPRAM**（Bioinformatics 2024, jiang-q19/scPRAM），本次已按 scPRAM 调研与下载。
- 选定下载 5 个方法（论文 + 代码均已落地，见下表路径）：
  **PerturbNet、CellFlow、SAMS-VAE、TxPert、scPRAM**。
- 与 PRIME-F 任务（Norman2019 combos + Systema 协议 + unseen 基因/组合）匹配度排序：
  **CellFlow ≥ PerturbNet > SAMS-VAE >> TxPert ≈ scPRAM**。
  - CellFlow、SAMS-VAE、PerturbNet 都原生支持"组合/复合扰动"或"unseen 扰动"且可逐数据集从零训练；
  - PerturbNet 与 SAMS-VAE 论文里**已有 Norman2019 实验**（但均为各自自定义 split，不是 Systema simulation split）；
  - TxPert（Nat Biotech 2026）与 scPRAM（Bioinformatics 2024）为"unseen 单扰动/跨细胞系(型)"方法，
    不支持组合基因扰动，主要作领域内对照与文献引用；scPRAM 论文未用过 Norman 数据集。
- 未下载但值得关注的第 6 候选：**PertAdapt**（Bioinformatics 2026, 用单细胞基础模型做 unseen 基因扰动预测，
  Norman/Replogle 上评估过）——license 未声明，适合下一轮补充（repo: github.com/BaiDing1234/PertAdapt）。

---

## 1. 选定 5 方法汇总表

| 方法名 | 年份/venue | 论文 PDF 路径 | 代码路径 | License | 支持 unseen? | 运行可行性评估 | 备注 |
|---|---|---|---|---|---|---|---|
| **PerturbNet** | 2025, Mol Syst Biol (EMBO)；bioRxiv 2022 | `ref-papers/PerturbNet.pdf` | `ref-code/PerturbNet/` (commit e1375b2) | **GPL-3.0** | 是：unseen 药物/基因（用 ESM 蛋白嵌入做 genotype embedding）；组合以配对方式进模型 | 中。官方有 `Benchmark_Norman_Example.ipynb`，但用**自定义 Norman split**（非 Systema simulation split），需要 scVI + GenotypeVAE + cINN 三段式训练，依赖过老（py3.7/tf1.15/scvi0.7.1；有 py3.10 版 `PerturbNet==0.0.3b1`）；论文有 Norman 结果但指标是 FID/R²/Pearson（分布级），**无 Systema corr/centroid 口径结果** | 分布级生成（预测完整细胞状态分布），welch-lab；pretrain 权重/数据在 HF `cyclopeta/PerturbNet_reproduce`（本环境下载超时，未取得体积） |
| **CellFlow** | 2025, bioRxiv (2025.04.11.648220v1)；代码持续更新 | `ref-papers/CellFlow.pdf` | `ref-code/CellFlow/` (commit 446ed60) | **MIT** | 是：flow matching + 组合条件嵌入（"additive/组合"设计，单扰动补 zero-token），论文演示基因 KO、药物、组合 morphogen、unseen 上下文预测 | 中高。JAX 框架，自带 encoder-decoder（PCA 空间 flow matching），**无需外部预训练权重、逐数据集训练**；输入为 anndata（含 condition/control 列）+ 每扰动嵌入（药物用指纹）；基因 KO 需自建基因嵌入与 Norman 数据 onboarding（repo 教程只有 pbmc/zebrafish/ineuron/combosciplex，**无 Norman 例子**）；需要 Python≥3.10 + JAX GPU | theislab，最灵活、最适合改成"新基因/新组合"基线；论文无 Norman2019 结果（2025-04 preprint, CC-BY-NC-ND） |
| **SAMS-VAE** | 2023, NeurIPS 36 (insitro) | `ref-papers/SAMS-VAE.pdf` | `ref-code/sams-vae/` (commit 10d781c) | **CC-BY-NC 4.0（非商用！）** | 是（组合层面）：稀疏可加性机制位移 → 可从单扰动外推到**未见组合**；未见基因需先有该基因的机制位移（非严格 0-shot 基因） | 中。`download_datasets.py --norman` **原生支持 Norman**（~1.6GB），`paper/experiments/norman_ood` 与 `norman_data_efficiency` 即 Norman 实验（其自定义 OOD split）；单卡可用 `python train.py --config ...`，但完整复现依赖 redun+wandb+S3 预计算权重；split 需对齐 Systema simulation split | 论文明确做 Norman **OOD 组合** 外推，是"组合泛化"直接先例；注意 CC-BY-NC 商用限制 |
| **TxPert** | 2026, Nat Biotechnol (OA) | `ref-papers/TxPert.pdf` | `ref-code/TxPert/` (commit 08d82ee) | **Recursion 非商用 EULA** | 是：unseen 单基因扰动（KG 图上新节点）+ unseen 细胞系迁移 | 低（对本项目口径）。数据=Replogle K562/RPE1 + Nadig Jurkat/HepG2 + Adamson（GEARS 预处理流程，top5000 HVG），**无 Norman**；不做组合；输出为每"扰动×细胞系"的归一化表达（配 pickle+anndata）；uv+py3.12+CUDA12.4；checkpoint 首次运行自动下载（`cache/checkpoints`，名字如 K562_unseen_pert_gat.ckpt） | 2026 最强"unseen 基因/跨细胞系"参照系（多知识图谱 GNN：GAT/Exphormer，STRING+GO；论文最优还用了专有 KG，开源版仅公开 KG 子集）；商业使用受限 |
| **scPRAM** | 2024, Bioinformatics 40(5):btae265 (OA) | `ref-papers/scPRAM_PMC_fulltext.html`（PDF 被 OUP/PMC CDN WAF 拦截，存档同行评审全文 HTML + DOI） | `ref-code/scPRAM/` (commit a462429) | **MIT** | 部分：支持**未见细胞类型**（跨细胞系/型 0-shot 单扰动）；不支持组合、不处理"未见基因" | 低（对本项目 combos 口径）。面向"单扰动 × 跨细胞型"（论文用 PBMC 等，未用 Norman/Replogle/Adamson，全文无 combo 概念）；可作 Adamson/Replogle 单基因任务的补充对照，需自行适配 | PyPI: `scpram`；注意用户名单中 "scPRAMS" 不存在，此为原名 scPRAM |

### 单句方法摘要（选定 5 篇）

1. **PerturbNet**（Welch lab, Mol Syst Biol 2025）：用 scVI 潜变量 + "基因型 VAE"（含 ESM 蛋白嵌入，支撑未见基因）把扰动映射成潜空间位移，再用条件可逆流（cINN）解码回表达空间，从而预测**未见化学/遗传扰动的整细胞状态分布**。
2. **CellFlow**（Theis lab, bioRxiv 2025）：在"自编码器潜空间（PCA）"上用 flow matching 对单细胞状态做条件生成，扰动条件由可加性嵌入表示（单/组合药物、基因 KO、细胞因子、类器官方案），可外推未见条件/组合。
3. **SAMS-VAE**（insitro, NeurIPS 2023）：把扰动效应分解为**稀疏可加性"机制位移"**（每个基因/机制一个向量），组合效应=位移叠加，从而把训练中见过的单扰动外推到未见组合（Norman OOD 组合实验）。
4. **TxPert**（Recursion, Nat Biotech 2026）：在多个知识图谱（STRING/GO 等）上用图神经网络（GAT/Exphormer）对"基因/药物节点"取嵌入并预测其转录响应，实现**同细胞系内的 unseen 单基因扰动**与**跨细胞系迁移**（Replogle/Nadig/Adamson/LINCS）。
5. **scPRAM**（Jiang et al., Bioinformatics 2024）：以注意力机制把"对照细胞 + 扰动条件方向"映射为扰动后表达，主打**跨细胞类型（unseen cell type）的单扰动响应预测**，无需成对扰动-对照数据对齐。

---

## 2. 每个方法的运行可行性细评（对 Norman2019 / GEARS 格式 / Systema 协议）

前提：PRIME-F 现有数据为 `/workspace/systema/data/` 下 GEARS 格式 `perturb_processed.h5ad` + Systema simulation split `norman_simulation_{0,1,2}_0.75.pkl`；评估用 Systema 指标（delta Pearson、centroid accuracy）。以下"可行性"= 能否在官方数据格式/官方代码下以 Systema 口径跑出 Norman2019 数字。

- **PerturbNet**
  - 官方数据：自带 Norman 处理（`Norman_count.h5ad`，obs 含 `perturb_string`(g1/g2)、`num_gene_perturbed`、`if_remove`、holdout 标注，counts 层）→ 与 GEARS/Systema h5ad **不同 schema**，需写转换。
  - 官方结果：论文/notebook 有 Norman 数字（其自定义 unseen-holdout split），**不是 Systema 3-split 口径**。
  - 预训练权重：需要（scVI 700ep、GenotypeVAE、cINN，HF 提供），体积未知（本环境 HF API 超时未取到）；也可按官方流程自训（per-dataset，成本中等）。
  - 依赖：pin 老版本（py3.7 或 py3.10 替代版 PerturbNet==0.0.3b1），与 torch2.x 环境隔离成本高。
  - 结论：**可作 Norman baseline，但需适配 schema+split，并复现其三段训练**——工作量中等偏大；无法直接复用 Systema 的 `run_systema_eval` 输出格式（其输出为分布/样本，需自行抽 delta）。

- **CellFlow**
  - 官方数据：anndata（obs 需 condition/control 等列 + 每扰动嵌入），repro 教程含组合场景（ComboSci-Plex 药物组合）→ **结构上可接 Norman**（把每个 g1/g2 组合当 condition），但需自己写 gene-KO 嵌入与数据加载。
  - 官方结果：**无 Norman2019**（repo/docs 无）。
  - 预训练权重：不需要（AE 与 flow 均从零逐数据集训练）；JAX 依赖（GPU）。
  - 结论：**最适配做"新基因/新组合 0-shot"对照**（组合条件为可加嵌入、条件可分可加），但需要一次性的数据接入开发；Systema split 需自行实现。

- **SAMS-VAE**
  - 官方数据：`python download_datasets.py --norman` 原生下载 Norman（~1.6GB）；其论文实验 `norman_ood`（未见组合外推）直接可用。
  - 官方结果：论文有 Norman OOD 组合结果（其自有 split/指标），**无 Systema 口径**。
  - 预训练权重：不需要（自训）；可选下载 S3 预计算 checkpoint（需 aws cli）。
  - 依赖：py3.10 + 自带 conda lock；主流程 wandb/redun 可选，`train.py --config` 单机可跑。
  - 结论：作为"**组合外推 VAE 基线**"最容易复现到 Norman；需把其 split 换成 Systema simulation split、预测输出折算成 Systema delta 指标；注意 **CC-BY-NC**（论文/商用注意）。

- **TxPert**
  - 官方数据：单细胞缓存来自 Replogle/Nadig/Adamson（K562/RPE1/Jurkat/HepG2），无 Norman；onboarding 支持新数据集但要自写任务定义。
  - 官方结果：K562 unseen-perturbation 与 cross-cell-line 两组（无 Norman；无可比 Systema 指标）。
  - 预训练权重：需要（checkpoint 自动下载到 `cache/checkpoints`）；KG（STRING/GO）自动下载；另有公开版不含专有 KG。
  - 结论：**不适合作为 PRIME-F Norman-combo 直接基线**（非组合、无 Norman）；建议仅作文献/方法论引用或在 Replogle unseen-基因任务作横向对照。

- **scPRAM**
  - 官方数据：教程 PBMC 格式（自己的 key_dic：condition/cell_type/ctrl）；无 Norman。
  - 官方结果：跨细胞型预测（PBMC 等）。
  - 预训练权重：不需要。
  - 结论：**不适合 combos 基线**；若需要"attention 类单基因/跨细胞型"对照可在 Adamson/Replogle 单基因任务试用，需自行训练并适配数据。

### 综合建议（对 PRIME-F 论文对比图）
- 首选补跑：**CellFlow**（组合/新条件生成，MIT，无预训练依赖，最像"更强的近年基线"）+ **SAMS-VAE**（Norman 组合 OOD 直接先例，注意非商用）+ **PerturbNet**（unseen 基因的分布级生成，GPL）。
- 备选/引用：TxPert（unseen 单基因、2026 Nat Biotech）、scPRAM（unseen 细胞型）、PertAdapt（unseen 基因 + 基础模型，Bioinformatics 2026）。

---

## 3. 调研过但未下载/不选为基线的候选（survey）

| 方法/框架 | 年份/venue | 为何未选（或角色） | 论文/代码线索 |
|---|---|---|---|
| **Systema** | 2025, Nat Biotechnol (10.1038/s41587-025-02777-8) | 即 PRIME-F 所用**评估协议/统一流水线**（实现 CPA/GEARS/scGPT + nonctl/matching），不是新预测器 → 不需要作为 baseline；如需对齐其数据处理可参考 repo | code: github.com/mlbio-epfl/systema（72★，Zenodo DOI）；含 Adamson/Norman/Xu2024/Replogle/Frangieh/Tian 等处理 |
| **chemCPA** | NeurIPS 2022 (code)，theislab | 化学扰动（Morgan 指纹）、针对"新药"；PRIME-F 已有 CPA 且任务是基因扰动 → 收益低 | github.com/theislab/chemCPA（MIT） |
| **PRnet** | 2024, Nat Commun 15(1) | 化学扰动生成模型（LINCS L1000/Sci-Plex，bulk+单细胞），**非基因扰动域** | github.com/Perturbation-Response-Prediction/PRnet（Apache-2.0；zenodo 权重/数据 ~ 平台内网，需额外下载） |
| **scPRAMS** | — | **不存在**（PubMed/EuropePMC/GitHub 0 命中）→ 疑为 scPRAM 之误 | — |
| **PertAdapt** | 2026, Bioinformatics (10.1093/bioinformatics/btag307)；bioRxiv 2025.11.21.689655 | 适配单细胞基础模型（scFoundation 等）做**unseen 基因**扰动预测，Norman/Replogle 评估过 → 与 PRIME-F 高度相关，**建议下一轮作为第 6 个候选**（license 未声明） | github.com/BaiDing1234/PertAdapt |
| **scArchon** | 2026, Genome Biol (10.1186/s13059-026-04104-z)；bioRxiv 2025 | 单细胞扰动模型的可扩展**基准框架**（类 Systema，非预测器） | 见 DOI/bioRxiv 10.1101/2025.06.23.661046 |
| **scFoundation** | 基础模型（Apache-2.0, biomap-research/scFoundation, 427★） | 通用单细胞基础模型 + 扰动任务（非专为 combo/Systema 基准设计，需大权重/语料），本项目暂不需要下载 | github.com/biomap-research/scFoundation |
| Nature Methods 简报 | 2025, Nat Methods (10.1038/s41592-025-02772-6) | "深度学习基因扰动预测尚未超越简单线性基线"——为综述/讨论引用背景（支持论文 motivation） | nature.com |

---

## 4. 下载物与出处（provenance）

**论文 PDF / 全文（ref-papers/）**
| 文件 | 来源 | DOI |
|---|---|---|
| `PerturbNet.pdf` (7.9MB) | EMBO Mol Syst Biol OA (Europe PMC PMC12322087) | 10.1038/s44320-025-00131-3（bioRxiv: 10.1101/2022.07.20.500854） |
| `CellFlow.pdf` (20.9MB) | bioRxiv v1 full PDF | 10.1101/2025.04.11.648220 |
| `SAMS-VAE.pdf` (4.5MB) | NeurIPS 2023 proceedings (papers.nips.cc) | NeurIPS 2023（Bereket & Karaletsos） |
| `TxPert.pdf` (3.9MB) | Nature Biotechnology（Unpaywall 确认 OA；publisher PDF） | 10.1038/s41587-026-03113-4 |
| `scPRAM_PMC_fulltext.html` (0.2MB) | **PMC 全文 HTML 存档**（peer-reviewed 全文；PDF 端点被 OUP/PMC Cloudflare WAF 从本环境拦截，多次重试失败） | 10.1093/bioinformatics/btae265（PMC11076148） |

**代码（ref-code/，git clone --depth 1）**
| 目录 | 仓库 | 大小 | commit | license |
|---|---|---|---|---|
| `PerturbNet/` | github.com/welch-lab/PerturbNet | 22MB | e1375b2 | GPL-3.0 |
| `CellFlow/` | github.com/theislab/CellFlow | 8.4MB | 446ed60 | MIT |
| `sams-vae/` | github.com/insitro/sams-vae | 31MB | 10d781c | CC-BY-NC 4.0 |
| `TxPert/` | github.com/valence-labs/TxPert | 89MB | 08d82ee | Recursion Non-Commercial EULA |
| `scPRAM/` | github.com/jiang-q19/scPRAM | 47MB（含 23MB 示例数据 train_pbmc.h5ad） | a462429 | MIT |

**限制与备注**
1. scPRAM 论文 PDF：academic.oup.com 与 pmc.ncbi.nlm.nih.gov 的 PDF 端点对本环境 egress IP 返回 Cloudflare 520/WAF 拦截（HTML 全文可正常读取），故存档 PMC 全文 HTML；DOI 可随时补 PDF。
2. PerturbNet 预训练权重体积：HuggingFace API 在本环境超时（curl exit 28），未能取得 `cyclopeta/PerturbNet_reproduce` 文件清单/体积（README 称包含各 benchmark 的 data + scVI/cINN/GenotypeVAE 权重）。
3. bioRxiv PDF 需浏览器型请求（wget + UA 成功；curl 默认被拒），后续下载 bioRxiv 时用 wget。
4. 并行 git clone 会触发 GitHub "expected flush after ref listing"（限流），需串行重试——本次最终 5 个仓库均完整。
5. 未安装任何包、未运行训练/实验（仅读代码/README/论文）。

**下一步建议（给 PRIME-F 组）**
- 优先为 CellFlow / SAMS-VAE / PerturbNet 各写一份"Systema 口径数据接入"最小适配（把 Systema simulation split 落到其官方输入 schema，把输出折算成 delta 预测并接 `run_systema_eval.py`）。
- 若需更强的 0-shot unseen-基因对照，补克隆 PertAdapt（小仓库）并按需处理其 scFoundation/scGPT 权重下载。
- 论文引用时注意许可证：sams-vae（CC-BY-NC）与 TxPert（Recursion EULA）仅限非商业复现/评审；CellFlow MIT、PerturbNet GPL-3.0、scPRAM MIT。

# 操作总结报告（2026-09-14）

> 本文件记录本轮操作的**任务需求、执行地址、操作内容、结果与遗留事项**。
> 与 `HANDOFF.md`（接手入口）、`CARE_FORMULA.md`（公式）、`CARE_COMPARISON.md`（对比）配套。
> 结论尽量限定在"本次测量范围内"，未复现的部分不作外推。

---

## 一、任务需求

本轮需求由以下几条依次提出，按时间顺序：

| # | 需求 | 落地情况 |
|---|---|---|
| 1 | 解析 CARE 的公式，说明每个字母的含义，并举例 | 已完成 → `CARE_FORMULA.md`（逐符号表 + 正反两个真实 trace） |
| 2 | 给出具体对比结果，确认是否在同一条件上比较，需含传统指标与更艰难的指标 | 已完成 → `CARE_COMPARISON.md` §1–§3 |
| 3 | 对比结果写入文档 | 已完成 → `CARE_COMPARISON.md` |
| 4 | 明确 CARE 的局限性与优势，定位为"比简单基线更好的、用于比较深度模型的基线" | 已完成 → `CARE_COMPARISON.md` §4–§6 |
| 5 | 告知方法文件与评估文件分别是哪几个 | 已回复（8 个方法文件 + 11 个评估文件 + 3 个对照基线文件） |
| 6 | 把本轮操作总结写入 md 文档，注明论文与各类代码的执行地址，以及任务需求 | 本文件 |

---

## 二、执行地址速查

### 2.1 代码仓库

| 项 | 值 |
|---|---|
| 仓库根目录 | `/workspace/code-dsh/PRIME-full` |
| 远程 | `git@github.com:mrzjcx/PRIME-Full.git` |
| 当前分支 | `prune/retrieval-audit`（已推送至 `bd44d8d`） |
| 主干 `main` | `6264dc5`（本轮未改动，未合并任何分支） |
| 仓库根推导 | `prime/config.py:4` `PROJECT_ROOT = dirname(dirname(abspath(__file__)))` |

### 2.2 论文与写作类文档

| 用途 | 路径 |
|---|---|
| 英文初稿（325 行，22 节，20 条参考文献） | `PAPER_DRAFT.md` |
| 论文方案（定位/差异化/9 章大纲） | `PAPER_PLAN.md` |
| 图注与补充材料索引 | `FIGURE_LEGENDS.md` |
| 投稿前清单 | `SUBMISSION_CHECKLIST.md` |
| 方法学专题（检索通路） | `paper/method_retrieval_pathway.md` |
| 伪代码与架构图（形状/超参标注） | `paper/pseudocode_PRIME-F.md` |
| 文献库（16 文件 / 68 MB，按主题分 4 目录） | `/workspace/data/ref-papers-new/` |

### 2.3 数据地址

| 数据 | 路径 | 备注 |
|---|---|---|
| 主数据集（Systema 参考格式） | `/workspace/systema/data/` | 含 `norman2019/`、`adamson2016/`、`replogle_k562/`、`dixit2016/`、`DixitCombo/`、`processed/` |
| Norman2019 单 split | `/workspace/systema/data/norman2019/norman2019_{0,1,2}.h5ad` | 约 2.0–2.2 GB/份 |
| 先验知识（STRING v12 / GO） | `/workspace/data/prior_knowledge/` | `9606.protein.links.v12.0.txt.gz`、`9606.protein.aliases.v12.0.txt.gz`、`go-basic.obo`、`goa_human.gaf.gz` |
| 后补数据集（原始下载） | `/workspace/data/new_datasets/` | TianKampmann2021 CRISPRi/a、ReplogleWeissman2022 rpe1 |
| 后补数据集（已转换，gitignored） | `data_new/`、`data_rpe1_nosub/` | 仓库内相对路径 |
| Kang2017 配对设计 | `/workspace/data/kang_normalized_hvg.h5ad` | 13,576 细胞 × 5,000 基因 |
| SciPlex2 / SciPlex3 | `/workspace/data/SciPlex2_new.h5ad`、`/workspace/data/SciPlex3_K562.h5ad` | 配对状态边界实验用 |
| 输出目录 | `results/`（`prime/config.py:20`）、`checkpoints/`、`graphs/`、`figures/` | 由 `prime/config.py:24` 自动创建 |

> 数据根可用环境变量覆盖：`PRIMEF_DATA` / `PRIMEF_PPI_LINKS` / `PRIMEF_PPI_ALIASES` / `PRIMEF_GO_OBO` / `PRIMEF_GO_GAF`（见 `prime/config.py:8-17`）。

### 2.4 模型 / 方法代码入口

| 模型 | 文件 | 运行方式 |
|---|---|---|
| CARE（当前主方法，包化） | `care/model.py` + `care/retrieval.py`、`care/context.py`、`care/coverage.py` | 作为库导入：`from care import CARE` |
| PRIME-F-M（CARE 的脚本版，产出预测 CSV） | `experiments/pruned_model.py` | `python3 experiments/pruned_model.py --dataset norman2019 --seeds 0 1 2 --out-tag pf_m` |
| PRIME-F-CM（M + 交互头 + 共形） | `experiments/combo_model.py` | `python3 experiments/combo_model.py --seeds 0 1 2` |
| PRIME-F-P（kNN + Ridge + 交互 + 校准） | `experiments/retrieval_model.py` | 由 `audit_probe/*` 调用 |
| PRIME-F v31（检索通路） | `experiments/response_transfer.py` | 见 `work-flow.md` §14 |
| PRIME-F v33（深度对照） | `prime/model/prime_f.py` + `experiments/final_fusion.py` | `python3 prime/train.py --method v33` |
| Kang 状态条件化正式评测 | `experiments/kang_care_eval.py` | `python3 experiments/kang_care_eval.py` |

### 2.5 评估代码入口

| 用途 | 命令（在仓库根执行） |
|---|---|
| 同条件主对比（Systema + 传统 + 判别性指标） | `python3 audit_probe/dual_metrics.py --dataset norman2019 --display Norman2019 --data '/workspace/systema/data/norman2019/norman2019_{seed}.h5ad' --methods pf_m pf_cm pf_p v33 v31 gears additive --seeds 0 1 2 --out results/dual_metrics_all.csv` |
| 校准指标（WMSE / R²_w / mode collapse） | `python3 audit_probe/calibrated_metrics.py`（无 `--help`，直接执行，约 2–4 分钟） |
| 配对显著性检验 | `python3 analysis/paired_tests.py` |
| 检索 vs 全局平均 vs 随机邻居 | `python3 audit_probe/retrieval_vs_globalmean.py` |
| 置换检验（real / shuffle_bank / shuffle_graph / global_mean） | `python3 audit_probe/perm_retrieval.py`（耗时较长，建议后台运行） |
| 单条件端到端 trace | `python3 audit_probe/worked_example.py FOXF1+HOXB9` |
| 覆盖度分层与共形覆盖率图 | `python3 analysis/coverage_figure.py` |
| 数字自动核对（30 项） | `python3 analysis/verify_numbers.py` |
| 文档-结果一致性核对（37 项） | `python3 analysis/verify_handoff.py` |
| CARE 单元/集成测试（12 项） | `python3 care/test_care.py` |

---

## 三、本轮操作内容

### 3.1 审计并修正两处"静默退化"的口径问题

这类问题的共同特征是不报错、结果表面正常，因此通过逐基因对拍才暴露。

**问题 A：无嵌入基因的零向量判定时机（`experiments/pruned_model.py:91-97`）**

无嵌入基因在 z-score **之后**才被判定为零向量。全零行经 z-score 后成为 `(0-mean)/std`，
在本次数据上其范数约为 2.150，是一个非零向量，且 2703 个无嵌入基因共享同一方向。
后果是这些基因未进入"无嵌入 → 全局平均 Δ̄"的兜底分支，而是作为一个同向的"伪基因"参与 kNN；
同时使幅度校准系数由约 ×1.085 变为约 ×0.718。

**问题 B：嵌入预处理口径不一致（`care/retrieval.py:34-42`）**

`RetrievalReuse` 此前直接对原始嵌入做归一化，而 `pruned_model` 是先按维 z-score 再归一化。
两者余弦邻域不同，因此并非等价实现。现已补 `zscore` 开关（默认 `True`，对齐 `pruned_model`）
与 `no_emb_` 掩码。

**附带修正**：`care/model.py` 为 `CARE` 补上可选的全局幅度校准（`calib`，默认关）；
自动识别全尺寸 bank 的条件由 `a == b and a != c` 收紧为 `a == b != c`。

### 3.2 修复后的一致性核对

在 float32 精度下逐基因对拍 `CARE(use_context=False)` 与 `PRIME-F-M`：

| 范围 | max&#124;Δ&#124; |
|---|---|
| 全部 5045 个基因（calib 开/关均测） | 0.000e+00 |
| 117 个测试条件（条件级合成后） | 约 2.4e-07（浮点量级） |

即在本次测试范围内两者数值一致到浮点精度；`care/test_care.py` 12/12 通过。

### 3.3 修复对指标的影响（3 split 平均）

| 场景 | 指标 | 修复前 | 修复后 | Δ |
|---|---|---|---|---|
| 2-gene all | corr_all_allpert | 0.6024 | 0.6054 | +0.0030 |
| 2-gene all | corr_20de_allpert | 0.6942 | 0.7279 | +0.0337 |
| 2-gene all | mse_20de | 0.2675 | 0.2413 | −0.0262 |
| 0-seen | corr_all_allpert | 0.3312 | 0.3279 | −0.0033 |
| 0-seen | corr_20de_allpert | 0.4725 | 0.5367 | +0.0642 |
| 0-seen | mse_20de | 0.4257 | 0.3773 | −0.0484 |
| 2-gene all（pf_cm） | corr_all_allpert | 0.6027 | 0.6146 | +0.0119 |
| 0-seen（pf_cm） | corr_20de_allpert | 0.4803 | 0.5534 | +0.0730 |

多数指标改善，0-seen 的 `corr_all_allpert` 略有下降（−0.0033），其余两个指标族改善。
旧数字与旧预测文件已归档于 `results/_legacy_prefix_fallback/`，便于复核。

### 3.4 补齐两份文档

- `CARE_FORMULA.md`（304 行）：三个模块的公式与逐符号表（代码位置 / 形状 / 含义），
  以及正例（`FOXF1+HOXB9`）与反例（`MAP2K3+MAP2K6`）两个端到端 trace。
- `CARE_COMPARISON.md`（318 行）：同条件主对比表、Wilcoxon 配对检验、
  校准指标对比、CARE 的优势与局限。

### 3.5 记录一条对旧表述的限定

此前文档中有"复用已测响应在 0-seen 上稳定优于 GEARS 与加性基线"的表述。
本轮在 41 个**未见单基因**测试条件上的测量结果如下：

| 策略 | corr | L2 误差 |
|---|---|---|
| 真实邻居检索（kNN + cos³） | 0.5391 | 3.3289 |
| 随机邻居检索（20 次平均） | 0.4462 | 3.9210 |
| 全局平均兜底 Δ̄ | 0.5485 | 3.3458 |

- 检索相对随机邻居的差异为 +0.0929（Wilcoxon p≈5.3e−07），提示嵌入邻居带有信息；
- 检索相对全局平均兜底的差异为 −0.0094（p≈0.71），在本次测量中未见显著差别。

`audit_probe/perm_retrieval.py` 的置换检验给出了方向一致的独立观察
（2-gene 的 0-seen 条件集：real 0.2408、shuffle_bank −0.0249、
shuffle_graph 0.2566、global_mean 0.2384；real 与 global_mean 相差约 +0.0024）。

因此旧表述已加限定：**在本次测试范围内，不宜把 0-seen 的表现主要归因于"检索找到了合适的生物学邻居"**，
其中有相当部分可由"扰动共享的共同响应程序"解释。
该限定已同步写入 `care/retrieval.py` 的 docstring 与 `CARE_COMPARISON.md` §5.1。

### 3.6 附带观察：`PRIME-F-P` 的 Ridge 分量

在同一批未见单基因条件上：

| 策略 | corr | L2 |
|---|---|---|
| 纯 kNN | 0.5391 | 3.3289 |
| 纯 Ridge | 0.2960 | 6.6655 |
| 0.85·kNN + 0.15·Ridge（PRIME-F-P 默认） | 0.5241 | 3.3892 |

即在本次测量中，Ridge 分量与混合权重都使结果变差（纯 Ridge 相对全局平均兜底 p≈1e−05）。
这与 `retrieval_model.py` 中"描述符 Ridge 回退：有效"的旧备注方向不一致，已记录待复核。

### 3.7 校验与版本管理

| 项 | 结果 |
|---|---|
| `analysis/verify_numbers.py` | 30/30 通过，无残留旧数字 |
| `analysis/verify_handoff.py` | 22 → **37 项**，全部通过（新增 13 项覆盖本轮新文档与新数字，另加 3 项置换检验核对） |
| `care/test_care.py` | 12/12 通过 |
| 提交 | `c185932`（修正 + 文档）、`bd44d8d`（置换检验确认） |
| 分支 | 仍在 `prune/retrieval-audit`，已推送；`main` 未动（`6264dc5`），未合并任何分支 |

---

## 四、本轮结论摘要

1. **公式与算例**：CARE 可拆为三个闭式模块（检索复用 / 连续状态条件化 / 覆盖度可信度），
   均不含神经网络的梯度训练；逐符号含义与端到端数值已落入 `CARE_FORMULA.md`。

2. **同一条件对比**：7 个方法 × 3 个 split 共享同一份 `results/dual_metrics_all.csv`，
   配对检验按 `(seed, condition)` 对齐，样本数一致。
   在双基因整体上 `pf_cm` 的 `corr_all_allpert`（0.6146）与 `corr_20de_allpert`（0.7320）居前。
   在最难的 0-seen 上，逐指标看：
   `corr_all_allpert` 为 pf_cm 0.3473、v31 0.3496、v33 0.3484，三者相差约 0.002，
   配对检验 p≈0.89，未见显著差别，pf_cm 位于 7 个方法的中上位置；
   `corr_20de_allpert` 为 pf_cm 0.5534、v33 0.5510、v31 0.5378，pf_cm 相对靠前；
   `mse_20de` 为 pf_cm 0.3709、v31 0.3928、v33 0.4144，pf_cm 在 7 个方法中最低。

3. **校准指标**：在 Norman2019 上 `pf_cm` 的 R²_w 为 0.4869（本次对比中最高）；
   GEARS 的 R²_w 为 −0.4857，其 mode collapse 为 0.5469（真值 0.0558）。

4. **定位**：CARE 在本次测试中适合作为"非深度方法的上界参照"与"共同响应程序混杂因素的显式对照"。
   深度模型相对 CARE 的增益，可作为"是否学到扰动特异信息"的一个较保守的下界估计。

5. **需要谨慎的表述**：CARE 在 0-seen 上的表现不宜主要归因于邻居检索（§3.5）；
   它不建模交互；其覆盖度分数只作为可信度提示，不构成覆盖率保证。

---

## 五、遗留事项

| # | 事项 | 说明 |
|---|---|---|
| 1 | `retrieval_model.py` 的 Ridge 分量复核 | §3.6 的观察与代码注释方向不一致，建议单独立项核实 |
| 2 | 检索库/嵌入的替代方案 | 当前嵌入覆盖 2583/5045（约 51%），响应库 68/5045（约 1.3%）；换先验是否会改变 §3.5 的结论尚未验证 |
| 3 | 交互项的建模尝试 | 目前加性假设；静态先验方向的多项尝试未获正收益，是否还有可行路径待评估 |
| 4 | 投稿格式 | LaTeX 转换与 300 dpi 出图取决于目标期刊，尚未确定 |
| 5 | 3 篇文献未能获取 | bioRxiv 对脚本访问返回空正文，Europe PMC 报告 OA=N；已有早期版本可参考 |
| 6 | `calibrated_metrics.py` 参数化 | 目前无命令行参数、直接全量执行，若需子集评测需改造 |

# HANDOFF — PRIME-F 边界研究（CARE）交接说明

> 状态: Round 12（收官）｜ 分支 `prune/retrieval-audit`（已推送；`main` 未动，仍在 `6264dc5`）
> 最后提交: 见 `git log --oneline | head`
> 本文件是**单一入口**：新会话读完本文件即可接手，无需重读全部历史。

---

## 1. 一句话

在 PRIME-F 项目上探索出一条与"再堆一个更大的 Transformer/GNN"不同的路线：
**先用统一协议量化"什么可预测、上限多少、协议让什么不可测"，再把幸存组件组装成
CARE（Context-Aware Retrieval Estimator）**，并把每一步的失败与纠错都留档。

---

## 2. 论文的四条贡献（数字全部经机器核对）

| # | 贡献 | 关键数字 | 证据文件 |
|---|---|---|---|
| **0** | **连续**细胞状态坐标可跨状态泛化（离散标签**完全无效**） | +0.0493, p=0.0004；one-hot +0.0000 | `KANG_CARE_RESULTS.md`、图 2 |
| **0b** | 且这条收益有**可量化的边界**：由状态效应信噪比 R 决定 | R=5.38→+0.049(p=0.005)；R=3.89→+0.011(p=0.58)；R=2.18→+0.003(p=0.95)；R=1.24（技术重复）→无定义 | `results/context_boundary.csv`、图 2(D) |
| **1** | 交互项大但静态先验不可达 | ‖I‖/‖add‖=0.487；cos=−0.372；垂直分量 55.5%；**上限 16.2% MSE** | `FIVE_TESTS.md`、图 1 |
| **2** | 覆盖度是免费的可信度分数 | 分层误差 **3.21×**，Spearman −0.517 | 图 3 |
| **3** | 共形覆盖率保证**结构性不可得** | 0-seen **0%**（名义 90%）；2-seen 97.7% 定位到交换性 | 图 3(C) |
| **4** | 校准后指标揭示第三种失效模式 | 检索**过度离散**(0.087 vs 真值 0.056)；加性/GEARS **坍缩**(0.683) | `results/calibrated_metrics.csv` |

---

## 3. 目录导航

| 路径 | 内容 |
|---|---|
| `PAPER_DRAFT.md` | 英文初稿（**325 行**，22 节，含 20 条参考文献；**19 DOI 全部 Crossref 验证**） |
| `PAPER_PLAN.md` | 论文方案（定位、差异化表、9 章大纲、审稿反驳应对） |
| `FIGURE_LEGENDS.md` | 3 张图的完整图注 + 补充材料 S1–S6 索引 |
| `SUBMISSION_CHECKLIST.md` | 投稿前 10 项已完成 / 8 项待办 / 3 件必须在投稿信说明的事 |
| `RESEARCH_DIRECTION.md` | **12 条实测发现**（编号 1/2/3/3b/4/6/9/10/11/12/13/14；缺 5/7/8 为历史跳号） |
| `LESSONS.md` | **7 次评估错误**——每一次都让结果偏向支持我们的方法 |
| `BOUNDARY_README.md` | 可发布仓库入口：快速开始 + 结果→脚本→产物对照 + 设计决策依据 |
| `OPERATION_SUMMARY.md` | **本轮操作总结报告**：任务需求、论文/代码/数据的执行地址速查、操作内容、结论摘要、遗留事项 |
| `CARE_FORMULA.md` | **公式逐符号解析 + 真实算例**（每个符号的代码/形状/含义、正反两个 trace） |
| `CARE_COMPARISON.md` | **同条件对比结果 + 优势与局限**（7 方法 × 3 split、配对检验、校准指标、§5.1 关键负面发现） |
| `care/` | CARE 模型（4 个源文件 + 12 项测试，含 Kang 集成测试）—— 结构见 §8 |
| `audit_probe/` | 支撑每条结论的测量脚本（可逐条复跑） |
| `analysis/` | 图与表生成 + **`verify_numbers.py`（30 项）** + **`verify_handoff.py`（22 项）** + `paired_tests.py`（配对显著检验） |
| `experiments/` | `kang_care_eval.py`（Kang 正式评测）、`pruned_model.py`（前作）等 |
| `figures/` | 图 1/2/3（脚本可重绘，改 dpi 即可出投稿版） |
| `/workspace/data/ref-papers-new/` | 文献库 16 文件 / 68 MB |

---

## 4. 复跑（全部实测可跑）

```bash
cd /workspace/code-dsh/PRIME-full
python3 care/test_care.py                      # 12 项测试（含 Kang 集成 → +0.0493）
python3 experiments/kang_care_eval.py          # 结果 0（Kang LOSO）
python3 audit_probe/context_boundary.py        # 结果 0b（边界曲线）
python3 audit_probe/interaction_ceiling.py     # 结果 1（16.2% 上限）
python3 analysis/coverage_figure.py            # 结果 2/3（覆盖度图）
python3 audit_probe/calibrated_metrics.py      # 结果 4（7 数据集校准指标）
python3 analysis/verify_numbers.py             # 30 项数字核对（每次改稿必跑）
```

---

## 5. 未完成项（诚实清单）

| 项 | 状态 | 说明 |
|---|---|---|
| LaTeX 排版 | ❌ | **需要目标期刊**（模板/字数/图规格因刊而异） |
| 图分辨率 | ⚠️ | 当前 170 dpi；期刊多要求 ≥300 dpi 或矢量，改 `savefig` 参数即可 |
| 作者/单位/通讯 | ❌ | 待补 |
| 文献库 3 篇关键论文 | ❌ | STATE / Molina&Zhang / Pan2026 —— **bioRxiv 硬拦截**（HEAD 200 但内容返回 17 B），本环境无解；Molina 早期版在 `ref-papers/ResponseDecomposition.pdf` |
| I_perp 的可复现性 | ❌ 结构性不可测 | Norman 三 split 表达值逐元素相同 → 无法判断 55.5% 是不可约噪声还是未触及的信号 |
| 状态条件化的外部验证 | ⚠️ **否定** | SciPlex2 上无显著增益 → 已转为边界条件（贡献 0b） |

---

## 6. 若要继续，建议做什么

| 优先级 | 动作 | 预期收益 |
|---|---|---|
| 高 | 指定期刊 → LaTeX 转换 + 图重绘 300 dpi + 字数核对 | 直接可投 |
| 中 | 找**第三个生物学状态配对设计**（R 介于 3–5）验证边界曲线单调性 | 把 R 的预测力从 3 点扩到 4+ 点 |
| 中 | 把交互项的 16.2% 上限用**机制先验**（DoRothEA regulon / 复合物成员）突破 | 目前 55.5% 垂直分量无任何公开先验可触及 |
| 低 | 主动学习：用覆盖度分数选择"该补测哪些基因" | 把可信度分数变成实验设计工具 |

---

## 7. 给接手者的三条警告

1. **先跑 `analysis/verify_numbers.py`** —— 本项目 7 次错误全部是"指标/统计口径陷阱"，
   每次都会让方法看起来更好。改任何数字前先过这道关。
2. **Norman2019 的三个 split 文件表达值逐元素相同** —— 任何"跨 split 比较"的设计都无效；
   论文里"3-seed"必须表述为"3 种 split 划分"。
3. **不要用"在全部细胞上聚类"得到的簇当细胞状态** —— SciPlex2 里 6/10 个簇由单一药物
   主导 >80%，这是"用结果定义输入"的循环。

---

## 8. 当前模型结构（CARE）

### 8.1 一句话

**无神经网络、无梯度训练**。三个模块全部是「查表 / 闭式最小二乘 / 加权平均」，
参数总量远小于前作的 1,010,501×9（v33：30 epoch、约 9 GPU·小时）。

### 8.2 公式

```
Δ̂(P, c) = Σ_{g∈P} Σ_j ω_j Δ_j / Σ_j ω_j        ← ① 检索式响应复用（无训练）
           +  Σ_k a_k(z_c) · B_k                ← ② 连续状态条件化（闭式 Ridge）
           (+ 尺度校准，见 experiments/pruned_model.py 的 --calib)

cov(g) = ½ [ max_j cos(z_g, z_j) + min(#邻居(cos>0.3)/10, 1) ]   ← ③ 覆盖度可信度
```

其中 z = 固定的外部 STRING node2vec 嵌入；z_c = 控制态表达的前若干个主成分；
B_k = 响应的低秩基（SVD 得到，r 个方向）。

### 8.3 代码结构（`care/`，实际文件与行数）

| 文件 | 类 | 公开方法 | 有效代码行 | 参数量 |
|---|---|---|---|---|
| `retrieval.py` | `RetrievalReuse` | `fit(bank, emb, meas_idx)` / `predict(idx)` | ~37 | **0** |
| `context.py` | `StateConditioner` | `fit(ctrl_states, responses)` / `transform_state(ctrl_vec)` / `predict(ctrl_vec, base=None)` | ~41 | 闭式（PCA 5 主方向 + Ridge 5×r + 低秩基 r×5045） |
| `coverage.py` | `CoverageEstimator` | `score(idx, emb, bank_idx)` / `score_gene_pair(i, j, emb, bank_idx)` | ~32 | **0** |
| `model.py` | `CARE` | `fit(...)` / `fit_context(...)` / `predict_delta(idx)` / `predict_delta_in_state(idx, ctrl_vec)` / `coverage(idx)` | ~53 | 组合上述三者 |

`CARE.__init__` 提供开关 `use_retrieval / use_context / use_coverage`，便于消融。

### 8.4 三个模块各自的实测依据（这是设计的全部理由）

| 模块 | 依据 | 反例（试过并否决） |
|---|---|---|
| ① 检索复用 | 0-seen `corr_all_allpert` 0.328（GEARS 0.231） | 13 个图传播变体全部判负（相似度传播 ≠ 迁移实测响应）。⚠️ **且检索 vs 全局平均兜底 p=0.71 无差别** → 0-seen 表现不可归因于邻居检索（`CARE_COMPARISON.md` §5.1） |
| ② 连续状态条件化 | Kang LOSO 0.865 → 0.916（**+0.049, p=0.0004**），五项对照排除平凡解释 | **离散 one-hot +0.000**（LOSO 下对新状态编码恒为 0）；细胞数协变量 −0.026；打乱标签 −0.023 |
| ② 的边界 | 收益随状态效应信噪比 R 上升（r=+0.92）：R=5.38→+0.049；R≤3.9→不显著；R=1.24（技术重复）→无定义 | SciPlex2 有配对结构但 R 不足 → 无增益 |
| ③ 覆盖度 | 分层误差 **3.21×**（Spearman −0.517），且随未见程度单调 | 共形覆盖率保证**结构性不可得**（0-seen 0%）→ 只报分数、不声称保证 |

### 8.5 与三个前作的关系（都在本仓库，作为对照保留）

| 模型 | 文件 | 结构 | 状态 |
|---|---|---|---|
| **PRIME-F v33**（最早） | `prime/model/prime_f.py` + `experiments/final_fusion.py` | GNN 三通道 + α 注意力 + FiLM + 三方融合，1.01M 参数 ×9 | 审计后判负（0-seen = −0.027），保留作对照 |
| **PRIME-F-P** | `experiments/retrieval_model.py` | 响应库 + kNN + Ridge + 交互项 + 幅度校准 | 实测 Ridge/交互项**从未生效** |
| **PRIME-F-M** | `experiments/pruned_model.py` | 3 模块（库 + kNN + 校准），172 行 | 2-gene all **0.6054** / 0-seen **0.3279**（3 split 平均） |
| **PRIME-F-CM** | `experiments/combo_model.py` | M + 显式交互头 + 覆盖度 + Mondrian 共形 | 2-gene all **0.6146** / 0-seen **0.3473**；**R²_w 0.4869 与 centroid_rank 0.0642 均为全项目最优** |
| **CARE**（当前，打包） | `care/` | 检索复用 + **连续状态条件化** + 覆盖度 | 本文方法。数值上 **≡ PRIME-F-M**（全 5045 基因 `max|Δ|=0.000e+00`），可作为深度模型的基线 |

### 8.6 已知的模型局限

1. **不声称任何覆盖率保证**（共形在组合 shift 下失效，根因是校准集与测试集覆盖度分布不重叠）。
2. **交互项方向不可预测**（五次独立检验；静态先验 MSE 改善上限 16.2%）。
3. **依赖可测的扰动特异信号**：弱效应数据（Tian，真值 collapse = −0.006）上三重口径全面劣于常数基线。
4. **状态条件化需要配对设计且 R 足够高**（见 §8.4 边界行）。
5. **检索在未见基因上不优于"直接输出全局平均"**：真实邻居 0.5391 / 随机邻居 0.4462（p=5.3e−07）/ 全局平均 **0.5485（p=0.71 n.s.）**。0-seen 的表现主要来自共同响应程序，不是邻居检索（`CARE_COMPARISON.md` §5.1）。
6. **无法建模交互**：2-seen 下纯忽略交互的全基因 L2 相对误差 **0.499**；且 `PRIME-F-P` 的 Ridge 分量有害（纯 kNN 0.5391 vs 0.85 混合 0.5241；纯 Ridge 0.2960，p=1e−05）。

---

## 9. 历次建议汇总（含本次会话中提出但未执行的）

### 9.1 已完成（在仓库中可查）

| 建议 | 落地位置 |
|---|---|
| 用统一协议 + 三指标族评估 | `analysis/`、`DUAL_METRICS_SUMMARY.md` |
| 消除融合权重的测试集选择瑕疵 | 已用贡献 0/0b 的边界框架替代"调权重取胜"叙事 |
| 加性/零知识基线进主表 | `calibrated_metrics.csv` 含 additive/zerolnowledge |
| 用校准后指标（WMSE / R²_w） | `audit_probe/calibrated_metrics.py`（6 数据集） |
| 补第二个/第三个配对设计验证 | `sciplex2_context.py`、`sciplex3_boundary.py` |
| 建数字自动核对防线 | `analysis/verify_numbers.py`（30 项） |
| 写交接文档 | 本文件 + `BOUNDARY_README.md` |

### 9.2 建议但**未执行**（需要你或后续会话）

| # | 建议 | 为什么没做 |
|---|---|---|
| 1 | **指定期刊 → LaTeX 转换 + 图 300 dpi + 字数核对** | 模板/字数/图规格因刊而异，需你给定目标期刊 |
| 2 | **文献库补 3 篇关键论文** | bioRxiv 硬拦截，本环境实测无解（需你提供网络路径或手动放入） |
| 3 | **找 R∈(3,5) 的第三个生物学状态配对设计** | 本地数据已排查（SciPlex2/3、Papalexi、GSM_new、GSE264667），无合适者；需下载新数据 |
| 4 | **用机制先验突破交互项的 16.2% 上限** | 需 DoRothEA regulon / 复合物成员等新数据源；当前 55.5% 垂直分量无任何已测先验可触及 |
| 5 | **把覆盖度分数做成主动学习工具**（选"该补测哪些基因"） | 属应用层扩展，未在本轮目标内 |
| 6 | **给 `care/` 加打包元数据**（`pyproject.toml`、版本号） | 若要对外发布为 pip 包 |
| 7 | **`results/*.csv` 受 .gitignore 限制** | 大产物未入库；汇总已以 `.md` 形式提交，如需原始 CSV 请从本地或 202 备份取 |

### 9.3 三条不要做的事（本项目已证否）

1. **不要再堆更大的 GNN/Transformer**：0-seen 上学习式通路是负贡献（−0.027），
   13 个图传播变体全部判负。
2. **不要用 PPI/GO/共表达先验去预测交互项方向**：五次独立检验，AUC 0.553 ≈ 随机，
   加共表达反而更差。
3. **不要用"在全部细胞上聚类"的簇当细胞状态**：SciPlex2 中 6/10 簇由单一药物主导 >80%，
   属"用结果定义输入"的循环。

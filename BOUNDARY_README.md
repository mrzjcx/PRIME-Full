# CARE / Boundary Study — 代码与复现入口

> 论文初稿: `PAPER_DRAFT.md` ｜ 方案: `PAPER_PLAN.md` ｜ 全部发现: `RESEARCH_DIRECTION.md`
> 纠错记录: `LESSONS.md` ｜ 文献库: `/workspace/data/ref-papers-new/`

本目录包含两类内容：
* **`care/`** —— 论文提出的模型（三个模块，全部无梯度训练）
* **`audit_probe/`** —— 支撑论文每一条结论的测量脚本（可逐条复跑）

---

## 1. 快速开始

```bash
cd /workspace/code-dsh/PRIME-full

# ① 模型自检（12 项测试，含在真实 Kang 数据上复现 +0.0493 的集成测试）
python3 care/test_care.py

# ② 论文三大结果，逐条复跑
python3 experiments/kang_care_eval.py        # 结果 3.1（表 KANG_CARE_RESULTS.md）
python3 audit_probe/interaction_ceiling.py   # 结果 3.2（16.2% 上限）
python3 audit_probe/conformal_coverage.py    # 结果 3.4（覆盖率 0%）
python3 analysis/coverage_figure.py          # 结果 3.3（覆盖度图）
python3 audit_probe/calibrated_metrics.py    # 结果 3.5（7 数据集校准指标）

# ③ 重新生成图表
python3 analysis/five_tests_summary.py       # 图 1 + FIVE_TESTS.md
python3 analysis/kang_figures.py             # 图 2 + KANG_TESTS.md
python3 analysis/coverage_figure.py          # 图 3
```

---

## 2. 论文结果 → 脚本 → 产物 对照表

| 论文结果 | 脚本 | 产物 |
|---|---|---|
| 3.1 连续状态坐标泛化（+0.0493, p=0.0004） | `experiments/kang_care_eval.py`、`audit_probe/kang_context_test.py`、`_robust.py` | `KANG_CARE_RESULTS.md`、`figures/kang_context.png` |
| 3.2 交互项 48.7% / −0.372 / 55.5% / 16.2% 上限 | `audit_probe/interaction_quant.py`、`interaction_ceiling.py`、`interaction_head_perseed.py` | `figures/interaction_boundary.png`、`FIVE_TESTS.md` |
| 3.3 覆盖度可信度（3.21×, Spearman −0.517） | `audit_probe/conformal_coverage.py`、`analysis/coverage_figure.py` | `figures/coverage_reliability.png` |
| 3.4 共形覆盖率结构性不可得（0% vs 90%） | `audit_probe/conformal_coverage.py`、`conformal_fix.py` | 同上图 (C) |
| 3.5 第三种失效模式 + 弱效应反转 | `audit_probe/calibrated_metrics.py` | `results/calibrated_metrics.csv` |
| 7 数据集双/三口径表 | `audit_probe/dual_metrics.py`、`summarize_dual.py` | `DUAL_METRICS_SUMMARY.md` |
| 新数据集接入（Tian/RPE1） | `audit_probe/prepare_new_datasets.py` | `data_new/`（gitignored） |
| 交互项判定与修正 | `audit_probe/interaction_head_cv.py`、`interaction_head_controls.py`、`interaction_head_robust.py` | — |
| 状态条件化边界（4 配对设计） | `audit_probe/context_boundary.py`、`sciplex3_boundary.py` | `CONTEXT_BOUNDARY.md`、图 2(D) |
| **交接文档数字核对** | `analysis/verify_handoff.py` | 22 项 |

---

## 3. 关键设计决策（每个都有实测依据）

| 决策 | 依据 | 反例（我们试过并否决的） |
|---|---|---|
| 检索复用已测响应，而非传播相似度 | 图/相似度传播净贡献 ≈ 0 | 13 个图传播变体全部判负 |
| 用**连续**状态坐标，不用离散标签 | 离散 one-hot 增益 **+0.000** | — |
| 交互头以 `‖add‖` 标量为主输入 | 7 个特征仅比单标量多 0.41 p.p. | 网络/GO/共表达特征 5 次检验全部无效或有害 |
| 只报告覆盖度分数，不声称共形保证 | 0-seen 覆盖率 **0%**（名义 90%） | 三种校准集构造全部失败 |
| 幅度校准用 `‖O_pert−μ_ctrl‖` | 用"库内 Δ 平均幅度"会过度放大 1.98× | 见 `experiments/retrieval_model.py` 注释 |
| 必须报告失败数据集 | Tian 上三重口径全面劣于常数 | — |

---

## 4. 数据依赖

| 数据集 | 路径 | 来源 |
|---|---|---|
| Norman2019 / Adamson2016 / Replogle K562 | `/workspace/systema/data/` | Systema 官方 |
| Tian CRISPRi/a、Replogle RPE1 | `data_new/`（由 scPerturb 转换，原始文件在 `/workspace/data/new_datasets/`） | scPerturb (Zenodo 7041849) |
| **Kang 2018**（配对设计） | `/workspace/data/kang_normalized_hvg.h5ad` | 本地已有 |
| 先验 | `/workspace/data/prior_knowledge/`（STRING v12、go-basic.obo、goa_human.gaf） | 外部数据库 |

---

## 5. 环境约束与已知限制

- **bioRxiv 对下载做硬拦截**（HEAD 返回 200，内容返回 17 B）：STATE、Molina & Zhang、Pan 2026
  三篇关键论文未能下载（Molina 的早期版本在 `ref-papers/ResponseDecomposition.pdf`）。
- **Norman2019 三个 split 文件的表达值逐元素相同**，只有 split 标签不同 →
  任何"跨 split 比较"的设计无效；"3-seed" 不是生物学重复。
- `results/*.csv` 受 `.gitignore` 限制，大产物不入库；汇总以 `.md` 形式提交。

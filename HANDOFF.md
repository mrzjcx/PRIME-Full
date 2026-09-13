# HANDOFF — PRIME-F 边界研究（CARE）交接说明

> 状态: Round 11 ｜ 分支 `prune/retrieval-audit`（已推送；`main` 未动，仍在 `6264dc5`）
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
| `PAPER_DRAFT.md` | 英文初稿（290 行，22 节，含 20 条参考文献；**19 DOI 全部 Crossref 验证**） |
| `PAPER_PLAN.md` | 论文方案（定位、差异化表、9 章大纲、审稿反驳应对） |
| `FIGURE_LEGENDS.md` | 3 张图的完整图注 + 补充材料 S1–S6 索引 |
| `SUBMISSION_CHECKLIST.md` | 投稿前 10 项已完成 / 8 项待办 / 3 件必须在投稿信说明的事 |
| `RESEARCH_DIRECTION.md` | **14 条实测发现**（本文档的科学主体） |
| `LESSONS.md` | **7 次评估错误**——每一次都让结果偏向支持我们的方法 |
| `BOUNDARY_README.md` | 可发布仓库入口：快速开始 + 结果→脚本→产物对照 + 设计决策依据 |
| `care/` | CARE 模型（5 模块 + 12 项测试，含 Kang 集成测试） |
| `audit_probe/` | 支撑每条结论的测量脚本（可逐条复跑） |
| `analysis/` | 图与表生成 + **`verify_numbers.py`（30 项数字自动核对）** |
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

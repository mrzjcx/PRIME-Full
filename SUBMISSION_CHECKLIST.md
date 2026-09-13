# 投稿前检查清单

> 生成: Round 9 ｜ 目标期刊: Bioinformatics / Briefings in Bioinformatics / Genome Biology

## ✅ 已完成

| 项 | 状态 | 证据 |
|---|---|---|
| 正文初稿（Abstract→References） | ✅ 22 节 | `PAPER_DRAFT.md` |
| **DOI 逐条验证** | ✅ **19/19 通过 Crossref** | 标题/年份全部匹配 |
| 数字声明自动核对 | ✅ **30/30 通过** | `analysis/verify_numbers.py` |
| 残留旧数字检查 | ✅ 无残留 | 同上（STALE 字典） |
| 图（3 张，矢量可重绘） | ✅ | `figures/*.png`（170 dpi，脚本可调） |
| 图注（含 n / 统计检验 / 公式） | ✅ | `FIGURE_LEGENDS.md` |
| 补充材料索引 S1–S6 | ✅ | `FIGURE_LEGENDS.md` |
| 代码可复跑 | ✅ 全部脚本实测 | `BOUNDARY_README.md` |
| 模型测试 | ✅ 12/12 | `care/test_care.py` |
| 局限性与负面结果 | ✅ | §3.5、§4.6、§5 |

## ⬜ 待完成（投稿工程）

| 项 | 说明 |
|---|---|
| LaTeX 排版 | 当前为 Markdown；需按目标期刊模板转写 |
| 图分辨率/格式 | 期刊多要求 ≥300 dpi 或矢量（PDF/EPS）；改 `dpi=300` 或 `savefig('.pdf')` 重绘 |
| 作者/单位/通讯 | 待补 |
| 字数统计与摘要限长 | Bioinformatics: 摘要 ≤250 词；需核对 |
| 数据与代码可用性声明 | 已有 `BOUNDARY_README.md`，需改为期刊要求的格式 |
| 伦理/利益冲突声明 | 待补 |
| 参考文献格式 | 当前为通用格式，需转目标期刊样式 |
| **文献库补全（可选）** | STATE / Molina&Zhang / Pan 2026 —— bioRxiv 硬拦截；Molina 早期版已在 `ref-papers/ResponseDecomposition.pdf` |

## ⚠️ 必须在投稿信中主动说明的三件事

1. **Norman2019 的三个 split 文件表达值逐元素相同** → 我们报告的是"split 间"变异，不是生物学重复。
2. **共形覆盖率在 0-seen 下为 0%** —— 我们因此**不声称任何覆盖率保证**，并给出结构性根因。
3. **开发过程中发现并修正了 7 次评估错误，每次都使结果偏向支持我们的方法** ——
   这些错误与三道防线独立成章（Supplementary S4），是结论可信度的直接证据。

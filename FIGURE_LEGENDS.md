# 图注（Figure Legends）与补充材料清单

> 配套 `PAPER_DRAFT.md` ｜ 图源: `figures/` ｜ 生成脚本见 `BOUNDARY_README.md`

---

## Figure 1 — `figures/interaction_boundary.png`

**The non-additive interaction term is large, but static gene-pair priors reach only a small
fraction of it.**

**(A)** Decomposition of the interaction term I(A,B) = Δ(A,B) − Δ(A) − Δ(B) into components parallel
(blue) and perpendicular (red) to the additive term Δ(A)+Δ(B), for all 171 measured double
perturbations in Norman2019 across three simulation splits. Percentages are energy shares,
Σ‖I_x‖² / Σ‖I‖², where ‖I_par‖ = ‖I‖·|cos(I, Δ(A)+Δ(B))| and
‖I_perp‖² = ‖I‖²(1 − cos²). **44.5%** of the interaction error lies in the parallel (scalar-reachable)
subspace and **55.5%** in the perpendicular subspace, which no scalar or network feature can address
by construction.

**(B)** Cross-validated improvement in interaction-term MSE over the trivial predictor I ≡ 0
(5-fold, split by gene pair, 10 random partitions; n = 113 measured pairs with complete features).
Bars: I ≡ 0 (grey); predicting the global mean interaction (light blue); a single scalar, the
additive magnitude ‖Δ(A)+Δ(B)‖ (mid blue); all seven scalar + network features (dark blue);
adding gene-pair-specific features including co-expression (red). The dashed line marks the
**16.2%** ceiling attained by scalar and network features; the single scalar already attains
15.81%, i.e. network features contribute 0.41 percentage points. Error bars omitted because
between-partition standard deviations are ≤1.6%.

---

## Figure 2 — `figures/kang_context.png`

**A continuous cell-state coordinate, not a discrete label, generalises across cell states.**

Data: Kang 2018 PBMC, one stimulus (IFN-β) profiled in ten annotated PBMC cell types
(185–2215 cells per stimulation condition). Evaluation is leave-one-cell-type-out (LOSO):
the response Δ of the held-out type is predicted and compared with its measured response by
Pearson correlation.

**(A)** Per held-out cell type (x-axis): the global-mean-Δ baseline (grey) versus conditioning on a
continuous cell-state coordinate — the leading five principal components of the type's control
(untreated) pseudobulk profile — mapped onto a low-rank response basis (blue). Mean 0.865 → 0.914,
**+0.0493**, every held-out type improving (range +0.019 to +0.097); Mann–Whitney U p = 0.0004.

**(B)** Pairwise cosine similarity of Δ across cell types (0.783) versus within a type (1.000 by
definition): responses are similar but far from identical across states. The between-state
difference in Δ is 5.38× the within-condition sampling noise, and the state-specific component
accounts for 28.4% of ‖Δ‖².

**(C)** Gain over the global-mean baseline for five controls: cell-count covariate (min cells per
condition; a single scalar) −0.026; a discrete one-hot encoding **+0.000** (structurally
unusable under LOSO, since an unseen type's encoding is the zero vector); the continuous coordinate
+0.049; shuffled state labels −0.023. Only the continuous coordinate helps.

**(D)** Boundary condition. Gain against the state-effect signal-to-noise ratio
R = mean‖Δ_i − Δ_j‖ / within-condition sampling noise, for four paired designs: Kang
(R = 5.38, gain +0.049, p = 0.005), SciPlex2 clustered on all cells (R = 2.18, +0.003, p = 0.95),
SciPlex2 clustered on vehicle cells only (R = 3.89, +0.011, p = 0.58), and SciPlex3 with
culture plate as the "state" (grey square; R = 1.24, gain not defined — only two plates, so
leave-one-state-out training leaves a single state). The grey point serves as a *validity check on
R itself*: culture plates are technical replicates of the same cell line, so their effects should be
indistinguishable from sampling noise, and indeed R ≈ 1. Across the three designs where a gain is
measurable, gain rises monotonically with R (Pearson r = +0.92). Paired design is necessary but not
sufficient; the benefit requires a sufficiently high state-effect SNR.
Note also that clustering all cells (treated and untreated together) makes "cell states" partly
defined by the perturbation: in SciPlex2, 6 of 10 clusters are >80% dominated by a single drug.

---

## Figure 3 — `figures/coverage_reliability.png`

**Retrieval-bank coverage is a free reliability score that stratifies error, but it carries no
coverage guarantee.**

Coverage of a gene g is defined relative to the retrieval bank as ½[max_j cos(z_g, z_j) +
min(#neighbours with cosine > 0.3 / 10, 1)], where z is a fixed external STRING node2vec embedding;
measured genes in the bank have coverage 1. For a gene pair, coverage is the minimum over the pair.
All panels: Norman2019, 227 two-gene test conditions across three simulation splits.

**(A)** Mean prediction error (1 − Pearson correlation with the perturbed-centroid reference) by
coverage quartile: 0.562, 0.469, 0.367, 0.175 from lowest to highest — a **3.21×** ratio.

**(B)** Per-condition coverage against prediction error; Spearman ρ = **−0.517** (n = 227).
Coverage also falls monotonically with the number of unseen genes (2-seen 1.000, 1-seen 0.840,
0-seen 0.752).

**(C)** Empirical conformal coverage at a nominal 90% (α = 0.10), using the nonconformity score
1 − correlation and a calibration set of measured training pairs, stratified by the number of
unseen genes: 2-seen **97.7%**, 1-seen 57.7%, 0-seen **14.3%** (overall 57.3%). The 2-seen subset
reaching nominal coverage isolates the failure to a violation of exchangeability rather than to the
conformal construction: in the standard simulation split every training double perturbation has both
genes measured, so the calibration set's coverage distribution cannot overlap that of test
conditions containing unseen genes.

---

# Supplementary Material

| # | 内容 | 文件 | 对应正文 |
|---|---|---|---|
| S1 | 静态基因对先验无法预测交互方向的五次独立检验 | `FIVE_TESTS.md` | §3.2, Fig. 1 |
| S2 | Kang 配对设计上的完整稳健性表（逐状态 + 四项对照） | `KANG_TESTS.md`、`KANG_CARE_RESULTS.md` | §3.1, Fig. 2 |
| S3 | 7 数据集 × 三指标族的完整结果 | `results/calibrated_metrics.csv`、`DUAL_METRICS_SUMMARY.md` | §3.5 |
| S4 | **自我纠错档案**：7 次评估陷阱（每次都会让方法看起来更好）与三道防线 | `LESSONS.md` | §3 全章 |
| S5 | 全部实现与复跑脚本 | `care/`、`audit_probe/`、`analysis/`、`experiments/` | Methods |
| S6 | 交互项判定的多 CV 种子与逐 split 复核 | `audit_probe/interaction_head_perseed.log` | §3.2 |

> **S4 说明**：我们把开发过程中的 7 次统计/评估错误独立成章，因为它们**每一次都使结果偏向
> 支持我们的方法**。这些错误、发现它们的对照实验以及最终防线（`analysis/verify_numbers.py`，
> 30 项自动核对）共同构成正文 §3 各结论可信度的直接证据。

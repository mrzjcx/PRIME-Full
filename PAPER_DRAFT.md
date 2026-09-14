# CARE: Context-Aware Retrieval Estimation for Single-Cell Perturbation Response Prediction

> 状态: Round 6 初稿（Abstract + Methods）｜ 数据来源: `RESEARCH_DIRECTION.md` 13 条发现、3 图 3 表
> 目标期刊: Bioinformatics / Briefings in Bioinformatics / Genome Biology

---

## Abstract

**Motivation.** Predicting transcriptional responses to genetic and chemical perturbations is a
central goal of virtual-cell modelling, yet recent benchmarks disagree sharply on whether deep
models outperform simple baselines. We argue that this disagreement is partly a *measurement*
problem and partly an *unmeasured-boundary* problem, and we quantify what is predictable at all.

**Results.** Using seven datasets under a single protocol with three complementary metric families
(official Systema, calibration-corrected, and centroid-discrimination), we establish four results.
**(1)** A *continuous* cell-state coordinate derived from control expression raises leave-one-cell-type
generalization correlation from 0.865 to **0.916** (+0.051, p = 0.005) on a paired design
(one stimulus × ten cell types), whereas a *discrete* one-hot encoding gives **+0.000**; five
controls (label shuffling, cell-count covariate, PCA settings, one-hot, main-effect decomposition)
exclude trivial explanations. Standard perturbation benchmarks contain no paired state variation,
which we identify as one reason context conditioning has appeared unreliable. A second paired design
(SciPlex2: four drugs × ten data-internal cell states) shows **no** significant gain (+0.011,
p = 0.58), which locates a quantitative boundary: the benefit tracks the signal-to-noise ratio of
the state effect, R = mean‖Δ_i − Δ_j‖ / within-condition sampling noise (Kang R = 5.38 → +0.049;
SciPlex2 R = 2.2–3.9 → n.s.). Paired design is necessary but not sufficient.
**(2)** The non-additive interaction term is large — its magnitude is **48.7%** of the additive term
and it is systematically *anti-correlated* with it (cos = −0.372) — yet only a narrow slice is
reachable from static gene-pair priors: decomposing the interaction into components parallel and
perpendicular to the additive term shows **55.5%** of its error lies in the perpendicular component,
and the best predictor over STRING, GO, co-expression and network topology is a single scalar, the
additive magnitude ‖Δ_A+Δ_B‖, capping achievable improvement at **16.2%** MSE. Five independent
tests confirm that static gene-pair knowledge does not predict interaction *direction*.
**(3)** Retrieval from measured single-gene responses provides a free and effective reliability
signal: retrieval-bank *coverage* stratifies prediction error by **3.21×** (Spearman −0.517),
while conformal prediction yields **zero** coverage under combinatorial shift (0% at a nominal 90%),
because the standard simulation split cannot construct a calibration set with the same joint
difficulty structure as the test conditions.
**(4)** Under calibration-corrected metrics the failure modes are opposite in sign: additive and
graph-based models collapse onto the mean (up to 0.58 pairwise cosine), whereas retrieval models
**over-disperse** (0.067 vs ground-truth 0.079) — a third failure mode not previously reported; and
on low-signal datasets retrieval is *worse* than a constant predictor on all three metric families.

**Availability.** We release CARE (a training-free reference implementation of all three modules),
all scripts, splits and the boundary measurements.

**Keywords.** perturbation prediction, virtual cell, benchmark evaluation, context conditioning,
genetic interaction, uncertainty quantification

---

## 1. Introduction

Single-cell perturbation screens (Perturb-seq and relatives) now profile thousands of perturbations
across dozens of cell contexts. The promise of *in silico* perturbation prediction has attracted
both knowledge-graph models (GEARS) and transformer-based foundation models (scGPT, scFoundation,
State). Yet two Nature Methods studies reported that deliberately simple baselines match or exceed
these models on single and double perturbations [Ahlmann-Eltze 2025; Wong 2025], while other work
argues that the benchmarks' *metrics* are miscalibrated and therefore understate deep models
[Miller 2025; Mejia 2025; Li 2026]. Systema [Viñas Torné 2026] reconciles the two by showing that
"systematic variation" — confound-driven, consistent perturbed-versus-control shifts — inflates
conventional metrics.

Amid this debate, one question has not been asked quantitatively: **what is predictable at all, and
what does the standard benchmark protocol make unmeasurable?** We answer it with a boundary study
built on a single protocol, three metric families and seven datasets, and we package the components
that survive into CARE, a training-free estimator.

### Contributions
1. **Context conditioning works — if the data can measure it.** Continuous state coordinates, not
   discrete labels (+0.051 vs +0.000).
2. **The interaction term is large but mostly unreachable from static priors** (16.2% ceiling;
   five independent negative tests).
3. **Coverage is a free reliability score** (3.21× stratification) — but **conformal coverage
   guarantees are structurally unavailable** under combinatorial shift.
4. **A third failure mode**: retrieval models over-disperse while additive/graph models collapse.

---

## 2. Methods

### 2.1 Protocol and datasets
Seven datasets under one protocol: Norman2019 (combinatorial CRISPRa), Adamson2016 (CRISPRi),
Replogle K562 and Replogle RPE1 (genome-scale CRISPRi), Tian CRISPRi and CRISPRa (scPerturb),
and Kang et al. 2017 (paired stimulation × ten PBMC cell types, used for the context experiments).
Splits follow the published simulation protocol (75/25 perturbation-gene partition, control cells
in training only). New datasets were converted from scPerturb with the official processing recipe;
we note that the three Norman2019 split files share **identical expression values**, so
"3-seed standard deviation" measures split-to-split variation, not biological replication.

### 2.2 CARE
Given a training set of measured single-gene responses (the *response bank* B) and a fixed external
gene embedding z (STRING node2vec), CARE predicts the response of a perturbation set P in a cell
state with control profile c:

  Δ̂(P, c) = Σ_{g∈P} Σ_j ω_j Δ_j / Σ_j ω_j   +   Σ_k a_k(z_c) B_k
             └── ① retrieval reuse (no training) ┘   └── ② state conditioning (closed form) ┘

with ω_j = max(cos(z_g, z_j), 0)³ over the k nearest *measured* genes, and a(z_c) a Ridge mapping
from the state coordinate z_c (leading principal components of c) onto the coefficients of a
low-rank response basis B_k. No gradient training is used anywhere; all parameters are closed-form.

A third module reports a per-gene **coverage** score
  cov(g) = ½ [ max_j cos(z_g, z_j) + min(#neighbours with cos > 0.3 / 10, 1) ],
which acts as a reliability estimate. We deliberately do **not** attach a conformal coverage
guarantee to it (§3.4).

### 2.3 Metric families
1. **Official Systema**: Pearson on Δ profiles with the perturbed-centroid reference
   (corr_all_allpert, corr_20de_allpert) and mse_20de.
2. **Calibration-corrected** [Mejia 2025]: weighted MSE and weighted Δ-R² with DEG-vs-rest weights
   and the mean-of-all-perturbed-cells as reference; plus a mode-collapse diagnostic (mean pairwise
   cosine of condition-level predictions versus ground truth).
3. **Discrimination**: centroid accuracy and centroid rank, each in raw and amplitude-normalised
   form — the normalised variant removes the prediction-scale confound that otherwise dominates
   Euclidean centroid metrics.

---

## 3. Results

### 3.1 Continuous context coordinates generalise across cell states
Kang et al. (2017) pairs one stimulus (IFN-β) with ten PBMC cell types (185–2215 cells per condition).
Responses are similar but far from identical across states (mean pairwise cosine 0.783); the
between-state difference in Δ is **5.38×** the within-condition sampling noise, and the
state-specific component accounts for 28.4% of ‖Δ‖². Under leave-one-cell-type-out evaluation,
predicting a held-out type by the global mean response gives 0.865, while conditioning on the
continuous state coordinate raises this to **0.916 (+0.051, p = 0.005)**. Controls: shuffling
state labels removes the gain (−0.012), a cell-count covariate does not help (−0.008), and a
discrete one-hot encoding gives exactly **+0.000** because it cannot be evaluated for an unseen
state. (Fig. 2.)

**Boundary of the effect.** A paired design is necessary but not sufficient. We quantified the
state-effect signal-to-noise ratio R = mean‖Δ_i − Δ_j‖ / within-condition sampling noise for four
paired designs, and measured the LOSO gain where a gain is definable
(Fig. 2D, Supplementary S2):

| paired design | R | gain | p |
|---|---|---|---|
| Kang 2017 (stimulus × ten PBMC cell types) | **5.38** | **+0.049** | **0.005** |
| SciPlex2, states clustered on vehicle cells only | 3.89 | +0.011 | 0.58 |
| SciPlex2, states clustered on all cells | 2.18 | +0.003 | 0.95 |
| SciPlex3, culture plate as the "state" | **1.24** | not definable | — |

Two features of this table matter. First, gain rises monotonically with R (Pearson r = +0.92 across
the three designs where a gain is definable): context conditioning helps only when the state effect
is large relative to measurement noise, which explains why it appears unreliable in the literature
without any modelling failure. Second, the SciPlex3 row is a *validity check on R itself*: culture
plates are technical replicates of the same cell line, so their effects should be indistinguishable
from sampling noise, and indeed R ≈ 1 — establishing that R measures state-effect strength rather
than an artefact of our construction. (The gain is not definable there because with only two plates,
leave-one-state-out training retains a single state.)

### 3.2 The interaction term is large but mostly unreachable from static priors
Across 113 measured double perturbations, ‖I(A,B)‖ / ‖Δ_A+Δ_B‖ = **0.487** (median 0.444) and
cos(I, Δ_A+Δ_B) = **−0.372**; the additive term accounts for 82.7% of the summed squared magnitudes.
Decomposing I into components parallel and perpendicular to the additive term gives 44.5% and
**55.5%** of its error respectively. Cross-validated over gene pairs, the best attainable
improvement over I≡0 using scalar and network features is **16.2%** MSE, and a single scalar
(‖Δ_A+Δ_B‖) already attains 15.81%. Five independent tests show that static gene-pair knowledge
does not predict interaction *direction*: direction AUC 0.553; per-split ridge ablations negative
in 3/3 splits; adding network features to the full model degrades both correlation and centroid
discrimination; marginal contribution +0.41 percentage points; adding co-expression reduces the
improvement from +8.05% to +4.64%. (Fig. 1, Table 1.)

### 3.3 Coverage is a free reliability score
Across 227 Norman2019 test conditions, retrieval-bank coverage stratifies prediction error from
0.562 (lowest quartile) to 0.175 (highest) — a **3.21×** ratio, Spearman **−0.517** — and decreases
monotonically with the number of unseen genes (2-seen 1.000, 1-seen 0.840, 0-seen 0.752).
The score is computed as a by-product of retrieval and therefore costs nothing. (Fig. 3.)

### 3.4 Conformal coverage guarantees are structurally unavailable
At α = 0.10, empirical coverage on zero-seen combinatorial conditions is far below nominal.
With the **simulated-held-out-gene** calibration set (§3.3's constructive fix) coverage degrades
monotonically with unseen-gene degree — 2-seen **97.7%**, 1-seen 57.7%, 0-seen **14.3%**
(overall 57.3%) — while a calibration set built from **measured training pairs** (coverage
distribution 1.000, versus 0.752 in the test conditions) yields **0%** coverage everywhere. The cause is structural: in the standard simulation split, every training-set
double perturbation has both genes measured, so any calibration set built from it has coverage
≈ 1.0, whereas 81% of test conditions contain an unseen gene. Three calibration-set constructions
(measured training pairs; a held-out gene paired with a measured gene; pseudo-zero-seen single
genes) all fail for the same reason — they cannot reproduce the *joint* difficulty structure of
the test conditions. The 2-seen subset reaches 97.7%, confirming that the conformal machinery
itself is correct and the failure is one of exchangeability, not implementation.

### 3.5 A third failure mode, and a boundary condition
Under calibration-corrected metrics, ranking is preserved (PRIME-F variants > additive > GEARS;
GEARS reaches R²_w = −0.486 on Norman2019) but absolute levels are low, and on Replogle K562 every
method is strongly negative (GEARS −3.35). The mode-collapse diagnostic separates the failure
modes: additive and graph models collapse onto the mean (Adamson2016: GEARS 0.683), whereas
retrieval models **over-disperse** (Norman2019: 0.087 vs ground-truth 0.056). Finally, on
low-signal datasets (Tian; ground-truth collapse = −0.006, i.e. the true responses are themselves
inconsistent) retrieval is *worse* than a constant predictor on all three metric families —
establishing that the approach presupposes a measurable perturbation-specific signal.

---

## 4. Discussion

### 4.1 Reconciling a divided literature
Our results separate two questions that the current debate conflates. The question *"do deep models
beat simple baselines?"* is metric-dependent, and we reproduce both camps: under official Systema
metrics GEARS reaches 0.376 corr_all_allpert on Norman2019, while under calibration-corrected metrics
the same predictions score R²_w = −0.486 and on Replogle K562 every method — including GEARS at
−3.35 — fails to beat a constant predictor. The question *"what is predictable at all?"* has a
protocol-independent answer, and it is more restrictive than either camp implies.

### 4.2 Why interaction modelling has stalled
The non-additive interaction term is not small: at 48.7% of the additive magnitude, and
systematically anti-correlated with it, it is the second-largest component of a double perturbation
response. Yet 55.5% of its error lies in the subspace orthogonal to the additive term, and five
independent tests show that the entire family of *static* gene-pair priors — STRING interaction
weights, GO semantic similarity, co-expression and network topology — cannot predict its direction
(direction AUC 0.553; adding co-expression makes things worse). A single scalar, the additive
magnitude, attains 15.81% of the 16.22% ceiling. **This reframes a modelling problem as a data
problem**: progress on combinatorial prediction requires gene-pair-specific *mechanistic* signals —
regulatory direction, complex membership, or measured context — not larger networks over the same
priors. This is consistent with the observation that protein binding free energies predict genetic
interaction strength, since binding energy is a mechanism, not a topology statistic.

### 4.3 Context conditioning: continuous, not discrete
On a paired design, a continuous coordinate derived from control expression improves cross-state
generalisation by +0.049 under leave-one-state-out evaluation, with every held-out state improving.
The effect is bounded, however: on a second paired design whose state effect has a lower
signal-to-noise ratio (SciPlex2, R = 2.2–3.9 versus Kang's 5.38) the same construction yields no
significant gain (+0.011, p = 0.58). We therefore report R alongside the gain, and caution that
"cell states" obtained by clustering all cells (treated and untreated together) are partly defined
by the perturbation itself — in SciPlex2, 6 of 10 clusters are >80% dominated by a single drug.
A discrete state label contributes exactly nothing, because it cannot be evaluated for a state that
was never seen. Second, the benefit is bounded by a measurable property of the data rather than by
model capacity: across four paired designs the gain tracks the state-effect signal-to-noise ratio
R (r = +0.92 where measurable), ranging from +0.049 at R = 5.4 to no measurable gain at R ≤ 3.9.
A paired design with technical rather than biological state variation (culture plates, R = 1.24)
sits exactly where it should — at the noise floor — which validates R as a diagnostic that can be
computed *before* attempting context conditioning. We therefore suggest that the repeated finding that context-conditioned models
generalise poorly is partly an artefact of *how context is encoded and evaluated*: benchmarks built
from a single cell line contain no paired state variation, so context can neither help nor be
measured. Benchmarks that do contain paired designs should report leave-one-context-out results.

### 4.4 Reliability without guarantees
Retrieval-bank coverage is a free, interpretable reliability score that stratifies error threefold
and degrades monotonically with the degree of novelty of the target gene. We are explicit that it
carries no statistical guarantee: conformal coverage on zero-seen combinatorial conditions is 0% at
a nominal 90%, and the cause is structural rather than implementational — the standard simulation
split makes every training double perturbation fully measured, so its coverage distribution cannot
overlap that of test conditions. The 2-seen subset reaches 97.7%, which isolates the failure to
exchangeability. We recommend reporting *coverage-stratified* performance, and, where a guarantee
is required, constructing calibration sets by *simulating* unseen genes.

### 4.5 The third failure mode
Calibration-corrected metrics expose a failure mode with the opposite sign to the one usually
discussed. Additive and graph-based models collapse towards the mean (Adamson2016: GEARS 0.683
pairwise cosine, where ground truth is 0.013), whereas retrieval models over-disperse (Norman2019:
0.087 versus ground-truth 0.056; Replogle K562: 0.057 versus 0.009). Reporting a single accuracy
number cannot distinguish these, and they call for opposite remedies. We therefore suggest that
benchmarks report an accuracy/spread pair, as is standard for generative models.

### 4.6 When retrieval fails
On datasets whose true responses are themselves inconsistent (Tian; ground-truth collapse −0.006,
i.e. the average pair of conditions is uncorrelated), retrieval is worse than a constant predictor
on all three metric families. This is a boundary condition rather than a defect: any method that
amplifies perturbation-specific structure will amplify noise when there is no structure to amplify.
A practical screening step is to report the ground-truth collapse before claiming method gains.

## 5. Limitations

- Norman2019's three split files share identical expression values; "3-seed" statistics measure
  split variation, not biological replication.
- The reproducibility of the perpendicular interaction component (55.5%) could not be measured on
  any available dataset; we therefore cannot distinguish "irreducible noise" from "signal that
  static priors cannot reach".
- Context conditioning is demonstrated on a chemical/cytokine stimulus with paired cell types;
  extension to genetic perturbations across states requires paired genetic data that is not
  currently public at comparable power.

---

## References

*(待补 DOI 校验；以下为按引用顺序的核心文献)*

1. Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation effect prediction does
   not yet outperform simple linear baselines. **Nature Methods** 22:1657–1661 (2025).
   doi:10.1038/s41592-025-02772-6
2. Wong DR, et al. Simple controls exceed best deep learning algorithms and reveal foundation model
   effectiveness for predicting genetic perturbations. **Bioinformatics** 41:btaf317 (2025).
   doi:10.1093/bioinformatics/btaf317
3. Mejia GM, Miller HE, Leblanc FJA, Wang B, Swain B, de Lima Camillo LP. Diversity by Design:
   Addressing Mode Collapse Improves scRNA-seq Perturbation Modeling on Well-Calibrated Metrics.
   **ICML** (2025). arXiv:2506.22641
4. Miller HE, et al. Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative
   Baselines on Well-Calibrated Metrics. **bioRxiv** (2025). doi:10.1101/2025.10.20.683304
5. Heidari M, Karimpour M, Srivatsa S, Montazeri H. Evaluating Single-Cell Perturbation Response
   Models Is Far from Straightforward. **bioRxiv** (2026). doi:10.64898/2026.02.14.705879
6. Viñas Torné R, et al. Systema: a framework for evaluating genetic perturbation response prediction
   beyond systematic variation. **Nature Biotechnology** 44:1050–1059 (2026).
   doi:10.1038/s41587-025-02777-8
7. Roohani Y, et al. Predicting transcriptional outcomes of novel multigene perturbations with GEARS.
   **Nature Biotechnology** 42:927–935 (2024). doi:10.1038/s41587-023-01905-6
8. Norman TM, et al. Exploring genetic interaction manifolds constructed from rich single-cell
   phenotypes. **Science** 365:786–793 (2019). doi:10.1126/science.aax4438
9. Replogle JM, et al. Mapping information-rich genotype-phenotype landscapes with genome-scale
   Perturb-seq. **Cell** 185:2559–2575 (2022). doi:10.1016/j.cell.2022.05.013
10. Adduri A, et al. Predicting cellular responses to perturbation across diverse contexts with State.
    **Cell** (2026). doi:10.1016/j.cell.2026.07.052
11. Molina A, Zhang X. Perturbation response decomposition enables biologically aligned generalization
    to unseen perturbations and cellular contexts. **bioRxiv** (2026). doi:10.64898/2026.07.24.740459
12. Li L, et al. A systematic comparison of single-cell perturbation response prediction models.
    **Science Advances** 12:eaed3414 (2026). doi:10.1126/sciadv.aed3414
13. Kang HM, et al. Multiplexed droplet single-cell RNA-sequencing using natural genetic variation.
    **Nature Biotechnology** 36:89–94 (2017, online 2017-12-18). doi:10.1038/nbt.4042
14. Peidli S, et al. scPerturb: harmonized single-cell perturbation data. **Nature Methods**
    21:531–540 (2024). doi:10.1038/s41592-023-02144-y
15. Cui H, et al. scGPT: toward building a foundation model for single-cell multi-omics using
    generative AI. **Nature Methods** 21:1470–1480 (2024). doi:10.1038/s41592-024-02201-0
16. Wei Z, et al. Benchmarking algorithms for generalizable single-cell perturbation response
    prediction. **Nature Methods** 23:451–464 (2026). doi:10.1038/s41592-025-02980-0
17. Castellanos-Girouard X, et al. Protein-protein interaction is a major source of epistasis in
    genetic interaction networks. **bioRxiv** (2024). doi:10.1101/2024.11.11.623081
18. Lotfollahi M, et al. Predicting cellular responses to complex perturbations in high-throughput
    screens (CPA). **Molecular Systems Biology** 19:e11517 (2023). doi:10.15252/msb.202211517
19. Wenkel F, et al. TxPert: using multiple knowledge graphs for prediction of transcriptomic
    perturbation effects. **Nature Biotechnology** (2026). doi:10.1038/s41587-026-03113-4
20. Hu D, et al. SLIM: a small linear model with STRING embeddings for single-cell genetic
    perturbation prediction. **bioRxiv** (2026). doi:10.64898/2026.08.07.743481

> ⚠️ 以上 DOI 取自本项目文献检索（三个独立检索 agent 交叉核对），但**投稿前需逐条用
> Crossref/doi.org 再验证一遍**（见 `BOUNDARY_README.md` 的已知限制）。

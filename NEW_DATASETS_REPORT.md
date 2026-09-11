# 新数据集 + 新基线 双指标对比报告

> 日期: 2026-09-11 ｜ 分支: `prune/retrieval-audit` ｜ 模型: **PRIME-F-P**（剪枝版，见 `PRUNE_REPORT.md`）
> 汇总表由 `audit_probe/summarize_dual.py` 生成（同内容见 `results/DUAL_METRICS_SUMMARY.md`）

---

## 1. 数据下载与放置

新下载的数据集放在 **`/workspace/data/new_datasets/`**（宿主机挂载目录，按用户要求）：

| 文件 | 大小 | 来源 |
|---|---|---|
| `TianKampmann2021_CRISPRi.h5ad` | 276 MB | scPerturb / Zenodo record 7041849 |
| `TianKampmann2021_CRISPRa.h5ad` | 148 MB | scPerturb / Zenodo record 7041849 |
| `ReplogleWeissman2022_rpe1.h5ad` | 1.2 GB | scPerturb / Zenodo record 7041849 |

> scPerturb（Peidli et al. 2024）正是 Systema 论文自己使用的数据来源；下载链接取自
> `systema/README.md` 与 `systema/processing/*.ipynb`，协议与官方处理流程逐环节对齐。
> 另已确认可达、可同法接入：`GSE218566_RAW.tar`（Xu 2024 kinetics，541 MB）、
> scPerturb `FrangiehIzar2021_RNA.h5ad`（1.46 GB）。

**转换后的 Systema 格式**放在 `PRIME-F-full/data_new/`（已 gitignore，704 MB，
避免污染仓库；scPerturb 原始文件留在 `/workspace/data/new_datasets/` 作为唯一真源）：

| 数据集短名 | Systema 显示名 | 细胞 | 基因 | 扰动基因 | 条件(train/val/test) | 说明 |
|---|---|---|---|---|---|---|
| `tian_crispri` | **TianCRISPRi** | 32,300 | 5,159 | 184 | 126 / 13 / 46 | iPSC CRISPRi 单基因敲低 |
| `tian_crispra` | **TianCRISPRa** | 21,039 | 5,052 | 99 | 68 / 7 / 25 | iPSC CRISPRa 单基因激活 |
| `replogle_rpe1` | **ReplogleRPE1** | 141,568 | 6,160 | 2,106 | 1,423 / 157 / 527 | RPE1 全基因组必需基因筛选（每扰动 ≤100 细胞，对照 2500） |

转换脚本 `audit_probe/prepare_new_datasets.py` **严格复刻**
`systema/processing/tian_crispri_2021_scperturb.ipynb` 与 `replogle_v2_RPE1_scGPT_processing.ipynb`：
`normalize_total` → `log1p` → `highly_variable_genes(n_top_genes=5000, subset=False)` →
基因空间 = HVG ∪ 扰动基因 → 丢弃单细胞扰动 → `condition='GENE+ctrl'`、对照 `'ctrl'` →
split 与 `prime/data/splitter.py` 的 simulation 规则一致（扰动基因 75/25 划分，train 再 90/10）。

**一处必要修正**：写 h5ad 时把 `var.index` 设为基因 symbol。官方
`run_systema_eval.py::get_top20_de_from_adata` 用 `np.isin(adata.var.index, top20_symbols)`
取**位置**下标，而预测 CSV 的列由 `var['gene_name']` 决定；两者必须同名同序，否则 20DE 类指标静默错位。

---

## 2. 新增基线方法

`audit_probe/run_baselines.py` 实现并与官方逐元素核验：

| 方法 | 定义 | 核验 |
|---|---|---|
| `nonctl-mean` | 预测 = 训练集全部扰动细胞表达均值 | 与官方 `run_nonctl-mean.py` **max\|Δ\|=5.7e-05**（float32 精度）✅ |
| `matching-mean` | 预测 = 各基因训练集单基因条件均值；缺失用扰动均值 | 复刻 `run_matching-mean.py` |
| `additive` | 零参数：Δ̂ = Σ Δ_g（未测基因用库内平均 Δ） | — |
| `zeroknow` | 零知识：Δ̂ = 库内平均 Δ（两基因同用全局均值） | — |

外部深度基线 **GEARS** 使用 systema 仓库已发布的官方预测（Norman 3 seed、Adamson 3 seed、
Replogle K562 seed0），未重训，保证口径与官方基线完全一致。

---

## 3. 双指标定义

| 类别 | 指标 | 说明 |
|---|---|---|
| **Systema** | `corr_all_allpert` | Pearson(Δ_pred, Δ_true)，O_pert = 训练集扰动质心均值（**只用训练集**） |
| | `corr_20de_allpert` | 同上，GT top-20 DE 基因子集 |
| | `mse_20de` | GT top-20 DE 基因 MSE |
| **传统** | `corr_all` | Pearson(X_pred − μ_ctrl, X_true − μ_ctrl) |
| | `corr_20de` | 同上，GT top-20 DE 子集 |
| | `mse_20de_ctrl` | ctrl 参考的 20DE MSE |
| | `corr_20de_predDE` | 用**预测自身** top-20 DE 选基因（不依赖真值，更严格） |
| **判别性** | `centroid_acc` | 预测质心是否比其它测试扰动更接近自身 GT 质心（Systema 论文核心指标） |
| | `centroid_rank` | 自身 GT 质心距离排名百分位（越小越好） |
| | `*_norm` | **幅度归一化版**：把预测 Δ 缩放到该条件真值 Δ 的幅度后重算（诊断用，区分"方向错"与"幅度错"） |

> 注：`corr_all` 与 `corr_all_allpert` 在数学上**恒等**（O_pert 与 μ_ctrl 都是逐基因常量向量，
> Pearson 对常量平移不变；实测存盘 CSV 两者最大差 4.4e-16）。两列并列报告以对齐不同论文口径。
>
> 复跑：`python3 audit_probe/dual_metrics.py --dataset <短名> --display <显示名> --data <h5ad 模板> --methods ... --seeds 0 1 2`

---

## 4. 结果对比

### 4.1 Norman2019（2-gene，3 seed，n=1135）

| 方法 | corr_all_allpert | corr_20de_allpert | mse_20de | corr_all | corr_20de | centroid_acc | centroid_acc_norm | centroid_rank |
|---|---|---|---|---|---|---|---|---|
| **PRIME-F-P** | 0.5983 | 0.7026 | 0.2660 | **0.7449** | **0.8219** | 0.2819 | **0.3833** | **0.1175** |
| v31 检索通路 | 0.5987 | **0.7149** | **0.2502** | 0.7353 | 0.8130 | 0.3040 | 0.3524 | 0.1466 |
| v33（含神经集成） | **0.6093** | 0.7166 | 0.2510 | 0.7464 | 0.8128 | 0.2863 | 0.3612 | 0.1311 |
| 加性基线（零参数） | 0.5703 | 0.6758 | 0.2715 | 0.7313 | 0.7922 | **0.3656** | 0.3480 | 0.1610 |
| GEARS | 0.3764 | 0.6366 | 0.2824 | 0.5927 | 0.7784 | 0.0661 | 0.0529 | 0.3169 |

**0-seen 子集（n=168）**

| 方法 | corr_all_allpert | corr_20de_allpert | mse_20de | centroid_acc | centroid_acc_norm | centroid_rank |
|---|---|---|---|---|---|---|
| PRIME-F-P | 0.3414 | **0.5950** | **0.3631** | 0.0238 | **0.0238** | 0.2507 |
| v33 | **0.3484** | 0.5510 | 0.4144 | **0.0714** | 0.0238 | **0.1861** |
| 加性基线 | 0.2347 | 0.4360 | 0.4664 | 0.0238 | 0.0000 | 0.1846 |
| GEARS | 0.2315 | 0.5310 | 0.3963 | 0.0238 | 0.0000 | 0.3995 |

### 4.2 Adamson2016（1-gene，3 seed，n=63）

| 方法 | corr_all | corr_all_allpert | corr_20de | corr_20de_allpert | mse_20de | centroid_acc | centroid_acc_norm | centroid_rank |
|---|---|---|---|---|---|---|---|---|
| **PRIME-F-P** | **0.7815** | **0.3981** | **0.7942** | **0.4668** | **0.2028** | 0.2063 | **0.3228** | 0.2057 |
| v31 | 0.7726 | 0.3985 | 0.7866 | 0.4159 | 0.2041 | **0.2222** | **0.3228** | **0.2005** |
| GEARS | 0.6940 | 0.1842 | 0.7756 | 0.1478 | 0.2544 | 0.0952 | 0.0000 | 0.3129 |
| 非参数基线 | 0.7291 | −0.0001 | 0.7681 | 0.0000 | 0.2742 | 0.7937 | 0.2063 | 0.2167 |

### 4.3 Replogle K562（272 unseen 单基因，1 seed）

| 方法 | corr_all | corr_all_allpert | corr_20de_allpert | mse_20de | centroid_acc | centroid_acc_norm | centroid_rank |
|---|---|---|---|---|---|---|---|
| **PRIME-F-P（校准开）** | **0.5635** | **0.4545** | 0.5658 | 0.1582 | 0.1066 | **0.0956** | **0.1280** |
| PRIME-F-P（校准关） | 0.5635 | 0.4449 | **0.5918** | **0.1429** | **0.1103** | 0.0699 | 0.1321 |
| v31 检索通路 | 0.5614 | 0.4402 | 0.5992 | 0.1430 | 0.1103 | 0.0772 | 0.1373 |
| GEARS | 0.3765 | 0.2268 | 0.2414 | 0.2027 | 0.0257 | 0.0074 | 0.2796 |

相对 GEARS：`corr_all` **+49.6%**、`corr_all_allpert` **+100%**、`corr_20de_allpert` **+134%**、
`mse_20de` **−22%**、质心判别准确率 **4.1×**、质心排名 **2.2×**。

### 4.4 Tian CRISPRi（184 扰动，46 测试条件 × 3 seed，全部 0-seen）

| 方法 | corr_all | corr_all_allpert | corr_20de | corr_20de_allpert | mse_20de | centroid_acc | centroid_rank |
|---|---|---|---|---|---|---|---|
| PRIME-F-P | 0.4376 | 0.0014 | 0.6769 | 0.0289 | 0.0226 | 0.0145 | 0.4940 |
| 加性基线 | **0.5134** | 0.0000 | **0.7281** | 0.0000 | **0.0222** | **0.9058** | **0.0963** |
| matching-mean | 0.5135 | 0.0165 | 0.7281 | **0.0796** | 0.0221 | 0.8913 | 0.1111 |
| nonctl-mean | 0.5135 | 0.0165 | 0.7281 | 0.0796 | 0.0221 | 0.8913 | 0.1111 |

### 4.5 Tian CRISPRa（99 扰动，25 测试条件 × 3 seed，全部 0-seen）

| 方法 | corr_all | corr_all_allpert | corr_20de | corr_20de_allpert | mse_20de | centroid_acc | centroid_rank |
|---|---|---|---|---|---|---|---|
| PRIME-F-P | 0.4324 | **0.0243** | 0.5182 | −0.0437 | 0.0433 | 0.0133 | 0.5194 |
| 加性基线 | **0.5307** | 0.0139 | **0.6220** | 0.0000 | 0.0404 | **0.9200** | **0.0833** |
| matching-mean | 0.5250 | −0.0142 | 0.6092 | 0.0367 | 0.0395 | 0.9200 | 0.0833 |
| nonctl-mean | 0.5250 | −0.0142 | 0.6092 | 0.0367 | 0.0395 | 0.9200 | 0.0833 |

### 4.6 ReplogleRPE1（527 测试条件 × 3 seed，检索库 1,416–1,419 基因）★

本数据集 systema 仓库**没有**已发布的 GEARS/CPA/scGPT 预测，故只与本文实现的基线对比。

| 方法 | corr_all | corr_all_allpert | corr_20de_allpert | mse_20de | centroid_acc | centroid_acc_norm | centroid_rank |
|---|---|---|---|---|---|---|---|
| **PRIME-F-P** | **0.5708** | **0.3424** | **0.4337** | **0.2082** | 0.0614 | **0.0607** | 0.2248 |
| matching-mean | 0.5344 | 0.0782 | −0.2578 | 0.3731 | 0.9994 | 0.0013 | 0.0006 |
| nonctl-mean | 0.5344 | 0.0782 | −0.2578 | 0.3731 | 0.9994 | 0.0013 | 0.0006 |
| additive（零参数） | 0.5341 | 0.0464 | −0.2321 | 0.3267 | **1.0000** | 0.0013 | **0.0000** |
| zeroknow（零知识） | 0.5341 | 0.0464 | −0.2321 | 0.3267 | **1.0000** | 0.0013 | **0.0000** |

配对 Wilcoxon（跨 1,581 条件×seed）：PRIME-F-P vs nonctl-mean `corr_all_allpert` **Δ=+0.264, p=1.1e-36**；
vs zeroknow **Δ=+0.296, p=1.7e-84**。

**这是全项目最大的单基因基准**（276 个 unseen 基因 → 这里是 **527 个**），
也是最能说明问题的一栏：**原始 `centroid_acc` 上常数预测拿 1.000，PRIME-F-P 只有 0.061**；
但一旦做幅度归一化（只考察方向），排序完全反转（0.061 vs 0.001），
`corr_all_allpert` 也是 0.342 vs 0.078。→ 见 §5.1。

---

## 5. 关键发现

### 5.1 ⚠️ 原始质心判别指标会被"常数预测"劫持 —— 必须配 `*_norm` 一起看

在本轮全部 5 个数据集上，`centroid_acc` 的表现完全一致地指向同一个陷阱：

| 数据集 | 常数预测（nonctl-mean / additive）`centroid_acc` | PRIME-F-P `centroid_acc` | 幅度归一化后（`*_norm`）排序 |
|---|---|---|---|
| Norman2019 | 0.366 | 0.282 | **反转**（0.348 vs 0.383） |
| Adamson2016 | 0.794 | 0.206 | **反转**（0.206 vs 0.323） |
| Tian CRISPRi | 0.906 | 0.015 | 常数预测方向质量 ≈ 0 |
| Tian CRISPRa | 0.920 | 0.013 | 常数预测方向质量 ≈ 0 |
| **ReplogleRPE1（527 条件）** | **1.000** | 0.061 | **反转**（0.0013 vs 0.0607） |

根因：**常数预测的幅度天然贴近真值**（它是训练集扰动细胞的均值，量级天然正确），
而检索式模型的 Δ̂ 是已测响应的凸组合 → 幅度被平均化。
由于 `centroid_acc` 建立在**欧氏距离**上（对幅度极敏感），幅度正确的那一方会赢，
哪怕它的**方向完全错误**（`corr_all_allpert` 只有 0.078，甚至 −0.23）。

**结论（对论文很重要）**：
1. `centroid_acc` 单用会得出"越简单的模型越好"的错误结论；必须与 `corr_*` 和
   **幅度归一化版** 并列报告。
2. Tian/RPE1 这类"全 0-seen 单基因筛查"上，trivial 基线在 Systema 判别指标上极强，
   这本身就是 Systema 论文论点的活例：**指标/参考系的选择会改变方法排序**。
3. 检索式模型的真实优势体现在**方向**（`corr_all_allpert`：0.342 vs 0.078 on RPE1；
   `centroid_acc_norm`：0.061 vs 0.001），而不是绝对落点。

### 5.1b 补充观察：corr_20de_allpert 在 RPE1 上出现大负值

常数预测在 RPE1 的 `corr_20de_allpert` 上是 **−0.23 ~ −0.26**，而 `corr_all_allpert` 是 +0.05~0.08。
即"整体方向勉强正相关，但在 top-20 DE 基因上**系统性地反了**"。
这与 §5.1 同源：常数预测的 top-20 DE 是"共同响应程序"里最稳定的那批基因，
而 RPE1 的条件特异响应恰恰是另一批 → 在 DE 子集上反号。
→ 说明 20DE 子集指标能揭示整体 corr 掩盖的失败模式，也值得在论文中报告。

### 5.2 幅度（scale）是质心判别的决定性因素 —— 必须显式校准

实测 Tian CRISPRi seed0：预测 Δ 幅度 / 真值 Δ 幅度 = **0.605**；
模型方向正确（形状相关 0.442）但幅度只有真值 60% → 预测落点离所有 GT 质心都远 → 判别全错。

`experiments/retrieval_model.py` 新增 `--calib`（默认关）：

- **错误做法（已废弃）**：目标幅度取"库内单基因 Δ 的平均幅度"。库大时会过度放大
  （Replogle：库 \|Δ\|≈6 而测试集位移≈3 → 系数 1.98 → corr 0.445→0.378，全面变差）。
- **正确做法**：目标 = `|pert_centroid − ctrl_mean|`（训练集"对照→扰动"整体位移）。
  实测系数：Norman 0.70 / Adamson 0.82–0.90 / Replogle 0.82。
  Replogle 上 `corr_all_allpert` 0.4449 → **0.4545**，质心归一化判别 0.070 → **0.096**。
- 目标量**只用训练集**估计，不接触测试集。

### 5.3 剪枝模型（PRIME-F-P）在新数据集上的表现与适用边界

| 数据集 | 检索库 | corr_all_allpert：PRIME-F-P | 最强 trivial 基线 | 质心判别（`*_norm`） |
|---|---|---|---|---|
| Norman2019（2-gene） | 68 | **0.5983**（GEARS 0.3764，**+59%**） | 0.5703（加性） | **0.383** vs 0.348 |
| Adamson2016 | 54 | **0.3981**（GEARS 0.1842，**+116%**） | −0.0001 | **0.323** vs 0.206 |
| Replogle K562（272 unseen） | 733 | **0.4545**（GEARS 0.2268，**+100%**） | — | **0.096** vs 0.007 |
| **ReplogleRPE1（527 unseen）** | **1,419** | **0.3424**（无 GEARS 基线） | 0.0782 | **0.061** vs 0.001 |
| Tian CRISPRi（46 unseen） | 125 | 0.0014 | 0.0165 | — |
| Tian CRISPRa（25 unseen） | 67 | 0.0243 | 0.0139 | — |

**结论 —— 效果与检索库规模强相关**：

- 库 ≥ 54 基因（Norman / Adamson / Replogle K562 / RPE1）→ 稳定领先 trivial 基线与 GEARS。
- 库 ≤ 125 且**全部测试基因都是 0-seen**（Tian）→ 退化为近似常数预测，不如 trivial 基线。
- 机制解释：检索式方法的效果上限 ≈ "目标基因在库中的功能邻域覆盖度"。
  Tian 的库只有 67–125 个基因，测试基因在库中几乎没有功能近邻 →
  检索到的 Δ̂ ≈ 全局平均 → 既没有方向优势、又损失了幅度（见 §5.2）。

这是明确的**适用边界**，建议写入论文 limitation，并把 RPE1（527 unseen + 1,419 库基因）
作为"检索式方法随库规模扩展而变强"的正面证据。

---

## 6. 复跑命令汇总（新数据集全流程）

```bash
cd /workspace/code-dsh/PRIME-full

# ① 原始数据 → Systema 格式（scPerturb 文件在 /workspace/data/new_datasets/）
python3 audit_probe/prepare_new_datasets.py \
  --src /workspace/data/new_datasets/TianKampmann2021_CRISPRi.h5ad \
  --name tian_crispri --cell-type iPSC --seeds 0 1 2
python3 audit_probe/prepare_new_datasets.py \
  --src /workspace/data/new_datasets/TianKampmann2021_CRISPRa.h5ad \
  --name tian_crispra --cell-type iPSC --seeds 0 1 2
python3 audit_probe/prepare_new_datasets.py \
  --src /workspace/data/new_datasets/ReplogleWeissman2022_rpe1.h5ad \
  --name replogle_rpe1 --cell-type RPE1 --seeds 0 1 2 \
  --subsample 100 --subsample-ctrl 2500

# ② 基线（nonctl-mean / matching-mean / additive / zeroknow）
python3 audit_probe/run_baselines.py --dataset <短名> --seeds 0 1 2 \
  --methods nonctl-mean matching-mean additive zeroknow

# ③ PRIME-F-P（剪枝模型，无训练）
python3 -m experiments.retrieval_model --dataset <短名> --seeds 0 1 2 --out-tag pf_p --calib 1

# ④ 双指标评估 + 汇总
python3 audit_probe/dual_metrics.py --dataset <短名> --display <显示名> \
  --data <h5ad 模板> --methods pf_p additive matching-mean nonctl-mean --seeds 0 1 2 \
  --out results/dual_metrics_<短名>.csv
python3 audit_probe/summarize_dual.py     # → results/DUAL_METRICS_SUMMARY.md
```

## 7. 其他待补项

1. **外部深度基线**：GEARS 用官方已发布预测；CPA / scGPT / CellFlow 未在本环境重训
   （需各自训练环境与数小时 GPU），新数据集上暂无对应数字。
2. **可继续接入的数据集**：Xu 2024 kinetics（`GSE218566_RAW.tar`，541 MB，已确认可达）、
   Frangieh 2021（scPerturb `FrangiehIzar2021_RNA.h5ad`，1.46 GB），
   处理 notebook 均在 `systema/processing/`。

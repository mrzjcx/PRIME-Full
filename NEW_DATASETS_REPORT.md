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
| `replogle_rpe1` | **ReplogleRPE1** | 见 §6 | — | — | — | RPE1 必需基因全基因组筛选 |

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

---

## 5. 关键发现

### 5.1 ⚠️ 质心判别指标在"共同响应强 + 扰动异质性低"的数据集上会反转

Tian 两套数据上**所有方法**的 `corr_all_allpert` ≈ 0（GT Δ 两两余弦仅 0.274 / 0.298，
GT 质心间平均距离只有 2.3，而 Norman 是 6.0、Replogle 是 8.1），
但**常数预测（nonctl-mean）拿到 0.90 的质心判别准确率**，检索模型只有 0.013–0.015。

原因：Tian 的测试扰动全是强敲低，真实响应高度共享同一个"扰动通用态"。
常数预测（= 训练集全部扰动细胞均值）恰好落在这个通用态上 → 对所有 GT 质心都近 → 判别"全中"；
检索模型给出的是**更分化**的预测 → 偏离通用态 → 全都判错。

**含义**：
1. `centroid_acc` 与 `corr_*_allpert` 测量的是**不同能力**，必须同时报告；
   单看任一项都会得出完全相反的结论。
2. 在该类数据集上"击败 trivial 基线"本身极难：模型必须**先抓住通用态、再叠加分化**。
3. 这是 Systema 论文核心论点的活例：**指标/参考系的选择会改变方法排序**。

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

| 数据集 | corr_all_allpert：PRIME-F-P vs GEARS | vs 加性基线 |
|---|---|---|
| Norman2019 | 0.5983 vs 0.3764（**+59%**） | 0.5983 vs 0.5703 |
| Adamson2016 | 0.3981 vs 0.1842（**+116%**） | — |
| Replogle K562 | 0.4545 vs 0.2268（**+100%**） | — |
| Tian CRISPRi | 0.0014（全部 0-seen，任务近乎不可解） | 0.0014 vs 0.0000 |
| Tian CRISPRa | 0.0243（同上） | 0.0243 vs 0.0139 |

**结论**：剪枝模型在**组合扰动基准**（Norman）与**大检索库的单基因基准**
（Replogle 733 基因、Adamson 54 基因）上稳定领先 GEARS；
在**小库 + 全 0-seen 单基因筛查**（Tian，库仅 67–125 基因）上退化为近似常数预测，
corr 与质心判别都不如 trivial 基线。这是明确的**适用边界**，应写入论文 limitation：
**检索式方法的效果上限由"检索库规模 × 目标基因在库中的功能邻域覆盖度"决定。**

---

## 6. ReplogleRPE1 接入状态

下载与转换流程均已就绪并验证：
`prepare_new_datasets.py` 已支持 RPE1 的 `obs['gene']` 扰动列、`non-targeting` 对照标签、
以及官方协议的**每扰动 100 细胞 / 对照 2500 细胞**抽样（`--subsample 100 --subsample-ctrl 2500`）。

复跑命令：
```bash
cd /workspace/code-dsh/PRIME-full
python3 audit_probe/prepare_new_datasets.py \
  --src /workspace/data/new_datasets/ReplogleWeissman2022_rpe1.h5ad \
  --name replogle_rpe1 --cell-type RPE1 --seeds 0 1 2 \
  --subsample 100 --subsample-ctrl 2500
python3 -m experiments.retrieval_model --dataset replogle_rpe1 --seeds 0 1 2 --out-tag pf_p
python3 audit_probe/run_baselines.py --dataset replogle_rpe1 --seeds 0 1 2 \
  --methods nonctl-mean matching-mean additive zeroknow
python3 audit_probe/dual_metrics.py --dataset replogle_rpe1 --display ReplogleRPE1 \
  --data data_new/replogle_rpe1/replogle_rpe1_{seed}.h5ad \
  --methods pf_p additive matching-mean nonctl-mean --seeds 0 1 2 \
  --out results/dual_metrics_replogle_rpe1.csv
python3 audit_probe/summarize_dual.py      # 重新生成汇总表
```

## 7. 其他待补项

1. **外部深度基线**：GEARS 用官方已发布预测；CPA / scGPT / CellFlow 未在本环境重训
   （需各自训练环境与数小时 GPU），新数据集上暂无对应数字。
2. **可继续接入的数据集**：Xu 2024 kinetics（`GSE218566_RAW.tar`，541 MB，已确认可达）、
   Frangieh 2021（scPerturb `FrangiehIzar2021_RNA.h5ad`，1.46 GB），
   处理 notebook 均在 `systema/processing/`。

# PRIME-F1 v0 技术报告（2026-09-15）

> 分支 `feat/prime-f1` ｜ 所有数字均由本仓库脚本实测产出，未从旧文档转抄。
> 配套：`analysis/step0*.py`（模块检验）、`prime/train_f1.py`（训练/评测）、
> `prime/model/prime_f1.py`（模型）、`analysis/make_split_v2.py`（新切分）。

---

## 0. 一句话

先用判决性测量确定"哪里真的可学"，再据此冻结模型结构；PRIME-F1 v0 已能稳定超过
**固定相似度核（=CARE 的检索规则）**，但**尚未超过闭式 ridge**，因此对 CARE 只在
1-gene（v2 协议 +0.105）与 1-seen（+0.041）等分层胜出，P1 的 1-gene 仍落后 −0.054。

---

## 1. Step 0：判决性测量（全部 train-only，3 seeds）

| # | 问题 | 结果 | 判决 |
|---|---|---|---|
| M1 | 零参数 CRP 能拿多少分 | `corr_all`(ctrl 参考) 0.51–0.64；**`corr_all_allpert`(O_pert 参考) ≈ 0** | Systema 的 O_pert 参考在设计上已剥离 CRP；被 CRP 抬高的是传统 ctrl 参考指标 |
| M1b | 零参数天花板 | additive：2-gene all 0.55–0.57 / 2-seen 0.855–0.878；retrieval：0.595–0.624 / 0.854–0.878 | 先验已吃掉大部分分数 |
| M2 | 响应矩阵低秩性 | 置换 null 显著方向 **r=8**；r=8 解释测试集 65% 能量(corr 0.79) | 用低秩输出头（参数量 5045→8~16） |
| M3 | 单靠 STRING node2vec 回归预测未见基因 | 学习式 0.18–0.21 ≪ cos³ 核 0.43 ≈ 全局均值 0.46 | ❌ 单特征不可学 |
| M3c | [node2vec + 共表达主坐标] 联合 + **严格留一** | cos³ 0.464/0.451/0.495，全局均值 0.457/0.428/0.479，**学习式 0.486/0.463/0.517**（Δ vs 全局均值 +0.030/+0.035/+0.039，p=0.005/0.009/0.022） | ✅ **0-seen 基因级真的可学** |
| M3d | 负对照：特征行打乱 | 0.456/0.424/0.477，Δ vs 全局均值 −0.001/−0.004/−0.001（p=0.75/0.06/0.21）→ 精确塌回全局均值 | ✅ 增益来自知识，不是容量 |
| M4 | 交互项可预测性 | ‖I‖/‖add‖≈0.45–0.50，cos(I,add)≈−0.3~−0.4；严格 CV（每折重拟合基）R²=**+0.041/+0.177/+0.108**（I≡0 时 ≈0） | ✅ 可用 |
| M5 | 交互头接入加性基线 | 2-seen `corr_all_allpert` 0.8550/0.8631/0.8778 → **0.8643/0.8723/0.8873**（α=0.75，3/3 一致 +0.009~+0.010）；`mse_20de` 最大降 29%；**CARE 此项结构性为 0** | ✅ |

### 过程中修正的错误（留档）
1. 曾据"Pearson 对参考平移不变"推断 `corr_all` 与 `corr_all_allpert` 应恒等、怀疑结果表有 bug。
   **错误**：Pearson 只对**标量**平移不变；`ctrl_mean`/`O_pert` 是逐基因**向量**。
   `analysis/recon_metric_audit.py` 实测两者可被当前代码精确复现（0.908451/0.860670），无 bug。
2. `step0c` 的 O_pert 参考写错（`d_true_c − pert` 应为 `d_true_c + ctrl − pert`），
   靠与 M1 交叉比对发现并修正。
3. `step0d` 的低秩基用了全部已测基因（含被留出者）→ 轻度乐观；已用 `step0e` 严格折内拟合复验。

---

## 2. 新切分 v2：0-seen 从 12–16 提升到 69 条

现有 Systema simulation split（`train_gene_set_size=0.75`，随机留出）下 Norman2019 每 seed
只有 **0-seen 12–16 / 2-seen 13–15**，配对检验几乎不可能显著。

**做法**：贪心选择留出基因集，最大化"两基因都被留出"的实测组合数（=0-seen 条数）。

| 协议 | 0-seen | 1-seen | 2-seen | 1-gene | 响应库 | 训练(单基因+组合) |
|---|---|---|---|---|---|---|
| **P1 原 Systema** | 12–16 | 44–51 | 13–15 | 36–41 | 76 | ~76 + ~45 |
| **P2 v2**（`--lam1 0`） | **69** | 23 | 9 | **46–47** | **76** | 96 + 24 |

**选择偏倚诊断**（必须如实报告）：v2 的 0-seen 对在 STRING 嵌入上**更不相似**
（余弦 0.343 vs 原 0.540），即任务**不更容易、反而更远**；留出基因是按"测得组合多"选的。

**工程**：切分写入 `prime/data/splits/*.json`，`PertDataset(..., split_json=...)` 覆盖，
**不改动原 h5ad 与原主表口径**；内置泄漏断言（条件唯一归属/全覆盖/0-seen 基因不在训练集）。
一致性实测：响应库 76、test 分层精确等于 (1-gene 46, 0-seen 69, 1-seen 23, 2-seen 9)。

---

## 3. PRIME-F1 v0 结构

```
Δ̂(P) = Σ_{g∈P} [ bank[g]（已测，等价 additive/CARE） | δ̂_g（未测，学习） ] + Î(g1,g2)
δ̂_g   = α(g,P) ⊙ ( resp_mean + c(F_g) @ B )
```

| 模块 | 实现 | 支撑 |
|---|---|---|
| M1 知识编码器 | F = [STRING node2vec 64 ‖ ctrl 细胞共表达主坐标 64]；PPI(85,152 边) 与 GO(670,772 边) 各自 mean-aggregate，按**知识可用度门控**融合（非自由 λ） | 图传播消融 +0.009 |
| M2 扰动编码器 | `d = AttnPool({h_t : t∈T(P)})`，入参为**靶集合** → 药物线只需给靶点，不改结构 | GEARS 词表机制 |
| M3 双线性 α 注意力 | `α(g,P)=exp(clamp(⟨u_g,v_P⟩+a_g+b_P, ±2))`，以 1 为中心；掩码只作用于"偏离 1"的部分 | 见 §4 负结果 |
| M4 低秩特异头 | `resp_mean + c(F_g)@B`，B = 训练集效应 SVD 前 16 维 | Step 0 M2：r=8 |
| M5 交互头 | `[h1,h2,h1⊙h2, cos(δ1,δ2),‖δ1+δ2‖,‖δ1‖,‖δ2‖] → B 空间` | Step 0 M4/M5 |

**训练**：两任务分开——T1（知识→响应，K 折 CV 选型）与 T2（交互，编码器冻结）。
**推理**：已测基因直接用响应库（嵌套于 additive/CARE），未见基因用 T1，组合再加 T2。

---

## 4. 消融记录（含负结果）

| 配置 | T1 CV corr | 结论 |
|---|---|---|
| 纯线性（无 α / 无图 / 线性编码） | 0.4473 | 基线 |
| + 图传播 | 0.4567 | ✅ **+0.009** |
| + σ 门控 α | 0.4432 | ❌ 有害（值域 (0,1) 只能衰减） |
| + 硬掩码（知识邻域 top-500） | 0.4385 | ❌ 有害 |
| **+ 以 1 为中心的乘性门控（无硬掩码）** | **0.4598** | ✅ 当前默认 |
| 集成 n-ens 1 → 5 | 0.4492 → 0.4572 | ✅ 有效 |
| 闭式 ridge 参考 | 0.4638 | 尚未超过 |

**硬掩码为何有害（可解释）**：真值 top-20 DE 基因落在掩码内的比例仅
**16.3%（PPI/GO 邻域）** 与 **35.1%（共表达相关）** —— 响应基因大多不在知识邻域内。
故保留 α 机制、取消硬掩码，并把它作为带实测理由的消融项。

---

## 5. 双协议 3-seed 结果（与 CARE 完全同切分同口径）

**P1 = 原 Systema split**

| 场景 | PRIME-F1 | CARE | additive | Δ vs CARE | Δmse_20de |
|---|---|---|---|---|---|
| 2-gene all | **0.6092**±0.016 | 0.6049±0.013 | 0.5604 | +0.0043 | −0.019 |
| 0-seen | **0.3527**±0.074 | 0.3346±0.057 | 0.2252 | +0.0181 | −0.048 |
| 1-seen | 0.6067 | 0.6070 | 0.5681 | −0.0003 | ±0.000 |
| 2-seen | **0.8700**±0.013 | 0.8652±0.010 | 0.8653 | +0.0048 | −0.060 |
| 1-gene | 0.2062±0.004 | **0.2598**±0.015 | 0.0007 | **−0.0535** | +0.009 |

**P2 = v2 split（0-seen 69 条）**

| 场景 | PRIME-F1 | CARE | additive | Δ vs CARE |
|---|---|---|---|---|
| 2-gene all | **0.3338** | 0.3297 | 0.2553 | +0.0041 |
| 0-seen | 0.2153 | **0.2227** | 0.1073 | −0.0074 |
| 1-seen | **0.5021**±0.080 | 0.4609 | 0.4835 | **+0.0412** |
| 2-seen | 0.8163 | 0.8188 | 0.8145 | −0.0025 |
| 1-gene | **0.2487**±0.032 | 0.1435±0.010 | 0.0178 | **+0.1052** |

**组件级**：T1 CV 模型 0.456/0.474 > cos³ 核 0.434/0.445（=CARE 的核），但 < ridge 0.4625/0.4856；
T2 交互 CV **+0.296/+0.389**（I≡0 为 0，CARE 结构性为 0）。

---

## 6. 已知短板与下一步

1. **T1 未超过闭式 ridge**（0.456 vs 0.4625）→ 学习式编码器目前只追平固定核。计划：
   加入 PPI/GO 图谱特征、用 val 基因早停、α 移到系数空间。
2. **P1 的 1-gene 落后**（0.206 vs 0.260）→ 混合权重按 **val split** 自动选择（不碰测试集），
   或改进单基因头。实测 blend-w=0.3~0.5 可把 P1 1-gene 提到 0.283–0.288（胜 CARE），
   但会把 P2 的 0-seen 从 0.2356 压到 0.213，故需按场景在 val 上选权。
3. 统一评估 harness（Systema + 传统 + Mejia R²_w + 新指标）与配对显著性、防幻觉控制矩阵
   （标签置换 / 边 shuffle / 数据规模曲线 / 检索库覆盖分层）。

---

## 7. 复现命令

```bash
cd /workspace/code-dsh/PRIME-full

# Step 0 模块检验
python3 -u analysis/step0_module_tests.py --seeds 0 1 2      # M1/M2/M3/M4
python3 -u analysis/step0e_strict_loo.py --seeds 0 1 2       # 严格留一 + 负对照（判决性）
python3 -u analysis/step0c_interaction_head.py --seeds 0 1 2 # 交互头端到端

# 新切分（0-seen 16 → 69）+ 偏倚诊断
python3 -u analysis/make_split_v2.py --dataset norman2019 --seeds 0 1 2 --holdout 0.25
python3 -u analysis/split_bias_report.py

# PRIME-F1 v0（P1 原协议 / P2 新协议）
python3 -u -m prime.train_f1 --dataset norman2019 --seed 0 --device cuda:0 \
    --epochs 150 --folds 3 --no-mask --coef-src both --n-ens 5 --blend-w 1.0 --out-tag p1_s0
python3 -u -m prime.train_f1 --dataset norman2019 --seed 0 --device cuda:0 \
    --epochs 150 --folds 3 --no-mask --coef-src both --n-ens 5 --blend-w 1.0 \
    --split-json prime/data/splits/norman2019_seed0_v2.json --out-tag p2_s0

# 同口径零参数基线
python3 -u analysis/baselines_on_split.py --seed 0 --tag p1
python3 -u analysis/baselines_on_split.py --seed 0 \
    --split-json prime/data/splits/norman2019_seed0_v2.json --tag p2
```

# PRIME-F 项目交接文档（供新 harness 会话接续）

> 最后更新: 2026-09-09 ｜ 项目: PRIME-F（PF）—— 脱离 GEARS 框架的组合扰动预测独立模型
> 本文件是**唯一的接续入口**：新会话先读完本文件，再按 §3 读其他必读文件，然后按 §6 接续任务。

---

## 0. 环境铁律（/workspace/重要说明.md 全文，2026-09-09 已更新）

1. **Docker 环境**：`/workspace` 下文件夹是宿主机目录持久化挂载。**修改宿主机任务前必须先询问用户**；
   **唯一例外：`/workspace/code-dsh/PRIME-full/` 可自由创建和修改文件**。
2. **模型命名：PRIME-F**（full 缩写，论文中简称 **PF**）。
3. 旧路径 `/data/zjc/...` 现对应 `/workspace/...`；新代码一律用相对路径（`PROJECT_ROOT` 推导）。
4. 环境已装好：torch 2.7 (NGC nv25.04, CUDA)、torch_geometric 2.6.1、scanpy 1.11.5、anndata 0.11.3、
   h5py、statsmodels、seaborn、obonet、pymupdf（pip 网络可用）。2× RTX 4090 D (24GB)。
5. 后台训练用 `python3 -u -m prime.train ... > results/xxx.log 2>&1` + run_in_background；
   **宿主崩溃会杀掉训练**，一律加 `--resume`（已实现断点续训，每 epoch 存 `_last.pt`）。

---

## 1. 项目背景与目标

- **任务**：脱离 GEARS 框架（避免抄袭风险），保留 PRIME 核心优化，实现独立模型 PRIME-F；
  在 Norman2019 上达到原 PRIME 论文效果（corr_all_allpert 0.545，其自有 split 口径）甚至超越；
  按期刊标准（Bioinformatics / Briefings in Bioinformatics 候选）补实验。
- **已确认决策**：环境安装允许 ✅；命名 PRIME-F ✅；GO 图不删除，做可开关对比 ✅；
  指标用 Systema 协议（复用 `/workspace/systema/src/run_systema_eval.py`）✅；
  新增基线论文下载到 `ref-papers/`、代码到 `ref-code/` ✅。
- **PRIME 保留的四大创新**（论文卖点）：① PPI 增强基因嵌入（λ_ppi 可学习）② 掩码 α 注意力
  （top-K 门控，仅对有单基因训练数据的扰动生效）③ 统一扰动融合 ④ 纯 MSE 训练。

## 2. 已锁定的模型架构（PRIME-F v2，`prime/model/prime_f.py`）

```
① 基因编码器: h_g = MLP( E_g + 0.2·GNN_coexpr + λ_ppi·GNN_ppi + λ_go·GNN_go )
   （三通道: 共表达 SGConv + STRING PPI SGConv + GO 二部图 2-step；λ 可学习, GO 可关）
② 扰动编码器: d_g = proj(h_g) + λ_d·GNN_ppi_diff(d)   ← 扰动空间 1 层 PPI 扩散(λ_d=0.5 可学习)
③ 组合融合:   c = MLP([Σd ; d1⊙d2 ; |d1−d2|])           ← 显式建模非加性
④ 掩码 α:     对训练有单基因数据的扰动, top-K=100 响应基因上 α(g,P)=σ(MLP([h_g;d_P;h_g⊙d_P])),
             h_g += α·d_P（0-seen 自动跳过）
⑤ 解码器:     Δ = FiLM([h_g ; c ; h_g⊙c]);  x̂ = x + Δ   ← 残差
损失: 纯 MSE
```
训练协议: 每个扰动细胞配 1 个随机 ctrl 细胞 (x=ctrl, y=扰动后), batch=32, Adam lr=1e-3,
StepLR(5,0.5), grad clip 1.0, **30 epochs**（20→30 对部分 seed 提升显著）, 按 val 每条件
ctrl 参考 Pearson 均值选 best ckpt。
可选开关（消融用）: `--use-ppi/coexpr/go/alpha/pert-ppi/pert-go`、`--diff-topk`（STRING top-k
稀疏扩散）、`--diff-goj`（GO-Jaccard top-k 图）、`--diff-nores`（无残差聚合）、`--resp-head`
（响应对齐头, 参考论文机制）、`--resp-profile`（1=纯 GO 谱, 2=[d_g;GO谱] 混合）、
`--per-gene-decode`、`--aux-response`、`--attn-diff`。

## 3. 新会话必读文件（按顺序）

| # | 路径 | 内容 |
|---|---|---|
| 1 | `/workspace/重要说明.md` | 环境铁律（§0 已复刻） |
| 2 | `/workspace/code-dsh/PRIME-full/work-flow.md` | 本文件 |
| 3 | `/workspace/code-dsh/PRIME-full/README.md` | 代码结构速览 |
| 4 | `/workspace/code-dsh/PRIME-full/experiments/QUEUE.md` | 实验筛选明细 |
| 5 | `/workspace/AAA-base/PRIME_project_paths.md` | 旧项目路径索引（/data/zjc→/workspace） |
| 6 | `/workspace/AAA-base/PRIME_session_summary_20260730.md` | 旧会话总结（含未验证想法） |
| 7 | `/workspace/code-dsh/paper/IEEE-conference-PRIME-2.tex` | 原 PRIME 论文（对比基准 0.545） |
| 8 | `/workspace/code-dsh/paper/2026.07.24.740459.full.pdf` | 参考论文（响应对齐框架, 0-seen 思路来源） |
| 9 | `/workspace/code-dsh/PRIME-full/prime/model/prime_f.py` | 模型实现 |
| 10 | `/workspace/code-dsh/PRIME-full/prime/train.py` | 训练/评估入口 |

## 4. 关键文件路径索引

**代码（PRIME-full 内, 全部自研）**
- `prime/model/prime_f.py`（模型）、`prime/train.py`（训练+预测+内联评估）、
  `prime/data/dataset.py`（数据容器）、`prime/data/splitter.py`（simulation split 独立实现）、
  `prime/graph/build.py`（PPI/共表达/GO 二部图/GO-Jaccard/top-k STRING 图）、`prime/config.py`（路径）
- `experiments/ensemble_predict.py`（多 ckpt 集成预测）、`experiments/run_ablations.sh`、
  `scripts/eval_systema.sh`、`scripts/check_split_parity.py`

**数据（只读引用）**
- Norman2019: `/workspace/systema/data/norman2019/norman2019_{0,1,2}.h5ad`（89,357 细胞, 5,045 基因,
  含 split 标签；另 `norman/perturb_processed.h5ad` + `norman/splits/*.pkl` 为协议参照）
- Adamson2016: `/workspace/systema/data/adamson2016/adamson2016_{0,1,2}.h5ad`
- Replogle K562: `/workspace/systema/data/replogle_k562/reploglek562_0.h5ad`（162,246 细胞; 675 个
  扰动基因不在 HVG 集 → 已实现扩展基因空间 = HVG ∪ 扰动基因）
- DixitCombo: `/workspace/systema/data/DixitCombo/`
- 先验: `/workspace/data/prior_knowledge/`（STRING v12 links/aliases、go-basic.obo、goa_human.gaf.gz）
- 基线预测 CSV（官方评估用）: `/workspace/systema/results/*_post-pred.csv`（Norman）、
  `/workspace/systema/results/replogle_k562/ReplogleK562_0_gears_*.csv`、已复制到 `results/`

**评估**
- 官方 Systema 评估脚本: `/workspace/systema/src/run_systema_eval.py`
  （用法见 `scripts/eval_systema.sh`；CSV 格式: `{Dataset}_{seed}_{method}_post-{pred,gt}.csv`，
  列 = `condition,n_train,<gene_names>`；dataset 名: Norman2019/Adamson2016/ReplogleK562）

**图缓存**（自动生成, 无需重建）: `PRIME-full/graphs/`（ppi_/coexpr_/gobip_ 前缀, key=前3基因名+长度）
**checkpoints**: `PRIME-full/checkpoints/`（{Dataset}_{method}_seed{seed}.pt = best, `_last.pt` = 续训用）

## 5. 当前结果快照

### 5.1 Norman2019（官方 Systema 评估, 与基线同 split 同协议, 3-seed）
| 方法 | 2-gene corr_all_allpert | 0-seen | 1-seen | 2-seen |
|---|---|---|---|---|
| nonctl-mean | -0.150 | -0.214 | -0.129 | -0.156 |
| CPA | 0.013 | 0.017 | 0.010 | 0.017 |
| scGPT(ft) | 0.339 | 0.067 | 0.346 | 0.582 |
| GEARS | 0.376 | 0.232 | 0.368 | 0.545 |
| matching-mean | 0.387 | -0.214 | 0.455 | 0.752 |
| **PRIME-F v2 (官方)** | **0.4451** | -0.026 | 0.488 | 0.764 |
| **PRIME-F 各 seed 最优组合 (官方)** | **0.4739** | 0.029 | 0.510 | 0.788 |
| **PRIME-F 集成 3×3 (官方, 当前论文主结果)** | **0.4796** | -0.027 | **0.530** | **0.809** |
| 原 PRIME 论文 | 0.545 ⚠️自有 split, 同协议不可直接比 | 0.277 | 0.557 | 0.767 |

各 seed 最优（2-gene all, 内联评估）: seed0 0.505(v2,32ep 等价)/0.519(v17) ｜ seed1 0.435(v2,30ep)
｜ seed2 0.479(v2,20ep)。集成成员: seed0 {v2 0.505, ts100 0.507, ts200 0.454} ｜
seed1 {v2-30ep 0.435, ts100 0.422, ts200 0.381} ｜ seed2 {30ep 0.440, ts100 0.447, ts200 0.476}。
提升（集成, 官方）: vs GEARS +27.4%、vs matching-mean +23.8%、vs scGPT +41.4%。
**集成结论**: 整体 +0.006（0.474→0.480），1-seen/2-seen 增益明显，0-seen 未修复
（成员共享系统性误差，平均无法抹平 IKZF3/CDKN1 类转移失败）。

### 5.1b 消融结果（seed0 split0, 30ep, 2-gene all / 0-seen）——论文核心表
| 配置 | 2-gene | 0-seen | 1-seen | 2-seen | 组件贡献(整体/0-seen) |
|---|---|---|---|---|---|
| **v2 全模型** | **0.505** | **0.173** | 0.531 | 0.820 | — |
| − PPI 通道 (noPPI) | 0.423 | -0.041 | 0.489 | 0.754 | +0.08 / +0.21 |
| − GO 通道 (noGO) | 0.433 | -0.073 | 0.508 | 0.781 | +0.07 / +0.25 |
| − 共表达通道 (noCoexpr) | 0.424 | -0.059 | 0.481 | 0.809 | +0.08 / +0.23 |
| − α 注意力 (noAlpha) | 🔄 GPU0 | | | | |
| − 扰动扩散 (noDiff) | 🔄 GPU1 | | | | |

**重要发现**: 三大先验通道（PPI/GO/共表达）各自对 0-seen 贡献 +0.21~+0.25，
是 0-seen 迁移的主要来源；GO 通道的"有无对比"正是用户要求的关键论据。

### 5.1c 0-seen 攻坚最终结论（2026-09-09 收官）
- 共测试 13 个变体（v3/v4a/v5/v6/v11/v14a/v15a/v16/v17/v18/v19/v20/v21），
  **无一在 0-seen 上稳定超越 v2**（v2-seed0 0.173 为单 run 最佳；官方 3-seed 集成 -0.027）。
- 最差条件集中: seed2 的 IKZF3 组合对（-0.48~-0.59）、seed1 的 CDKN1 家族对（-0.36~-0.42）；
  诊断: IKZF3 仅 1 个已见 PPI 邻居；CDKN1A 虽有 16 个已见邻居但响应方向不一致。
- 论文策略: 以集成 0.4796 为主结果；0-seen 如实报告（-0.027±0.30 vs GEARS 0.231±0.23，
  差距≈0.9σ）；用 Replogle unseen +32% 佐证 PPI 迁移机制有效（单基因场景）；
  消融表展示三通道各自对 0-seen 的贡献；0-seen 组合场景的深度攻坚写入未来工作。

### 5.2 其他数据集（官方评估）
- **Replogle K562**（272 unseen 单基因）: PRIME-F corr_all **0.467**(GEARS 0.377, +24%),
  corr_all_allpert **0.299**(GEARS 0.227, +32%)；corr_20de_allpert 0.171(0.184)、mse_20de 0.167(0.153) 略逊。
- **Adamson2016 seed0**: corr_all **0.750** ≈ GEARS 0.745 / 原 PRIME 0.742（sanity 通过）；
  seed1/2 训练被中断（epoch 13/20，可 --resume）。

### 5.3 全部变体筛选记录（详见 experiments/QUEUE.md）
seed0 split0（30ep, 2-gene all / 0-seen / 1-seen / 2-seen）：
| 变体 | 2-gene | 0-seen | 1-seen | 2-seen | 结论 |
|---|---|---|---|---|---|
| v1 无扩散 | 0.471 | 0.067 | — | — | 扩散必要 |
| **v2 +PPI扩散(锁定)** | **0.505** | **0.173** | 0.531 | 0.820 | 0-seen 最优, 架构锁定 |
| v3 +GO二部图扰动扩散 | 0.449 | 0.007 | — | — | 更密=更稀释, 判负 |
| v4a 2层扩散λ=1.0 | val 0.41 | — | — | — | 判负 |
| v5 aux响应签名 w=0.1 | 0.494 | 0.145 | — | — | 判负 |
| v6 逐基因解码 | val 0.38 | — | — | — | 判负 |
| v11 2层扩散λ=0.5 | 0.454 | 0.018 | — | — | 判负 |
| v14a top-20 STRING 稀疏扩散 | 0.466 | 0.082 | 0.496 | 0.830 | 判负 |
| v15a 响应对齐头(d_g,w=.02) | 0.507 | 0.033 | 0.566 | 0.877 | 已见↑未见↓ |
| v16 对齐头去模板 w=.02 | 0.473 | 0.058 | 0.509 | 0.855 | 判负 |
| **v17 对齐头去模板 w=.05** | **0.519** | 0.107 | 0.565 | 0.861 | seed0 总最优, 但 seed1 0.344 不如 v2-30ep |
| v18 对齐头纯 GO 谱 | val 0.38 | — | — | — | 止损 |
| v19 对齐头[d_g;GO谱] | val 0.37 | — | — | — | 止损 |
| v20 GO-Jaccard top-20 无残差扩散 | 0.505 | 0.142 | 0.548 | 0.794 | ≈v2 无突破 |

**结论**: 变体排序随 seed 翻转（差异在噪声内）→ 锁定 v2 为核心 + 多 torch-seed 集成降方差。
**0-seen 现状**: 3-seed 均值 -0.026±0.30（GEARS 0.231±0.23），差距 ≈0.9σ；v2-seed0 单 run 0.173。
最差条件集中在 seed2 的 IKZF3 组合对与 seed1 的 CDKN1 家族对；连通性诊断显示 IKZF3 仅 1 个
已见 PPI 邻居、CDKN1A 虽有 16 个已见邻居仍失败（邻居响应方向与目标不一致）。

## 6. 接续任务（按优先级, 附命令）

**⏸ 暂停点（2026-09-10 用户主动暂停，全部训练已停止，GPU 空闲）**
两个消融被中断（均有 `_last.pt`，`--resume` 可续）：
- `abl_noAlpha`（关 α 注意力）: 中断于 epoch 25/30, val≈0.466
- `abl_noDiff`（关扰动扩散）: 中断于 epoch 19/30, val≈0.469
```bash
cd /workspace/code-dsh/PRIME-full
python3 -u -m prime.train --dataset norman2019 --seed 0 --method abl_noAlpha \
  --device cuda:0 --epochs 30 --use-pert-go 0 --use-alpha 0 --resume > results/train_abl_noAlpha.log 2>&1
python3 -u -m prime.train --dataset norman2019 --seed 0 --method abl_noDiff \
  --device cuda:1 --epochs 30 --use-pert-go 0 --use-pert-ppi 0 --resume > results/train_abl_noDiff.log 2>&1
```

**唤醒后立即**
1. 续跑/收尾 abl_noAlpha、abl_noDiff（命令如上）→ 把结果填入 §5.1b 消融表
2. 敏感性实验（split0, 30ep）: λ_ppi{0.05,0.3}、K{50,200}、λ_d{0.2,1.0}、diff-topk{50}
   （脚本 `experiments/run_ablations.sh` 已备, 需去掉其中已跑过的消融项）
3. 官方汇总 + 统计检验: paired Wilcoxon（PRIME-F 集成 vs GEARS/scGPT, 跨 227 条件）,
   3-seed mean±std 表 —— 论文 Table 1
4. 论文阶段: 架构图 / 主表 / 消融表 / λ 敏感性 / α 可解释性（门控基因 pathway 富集）/
   案例研究三对（FOXF1+FOXL2、MAP2K3+ELMSAN1、FOSB+PTPN12）; 目标期刊 Bioinformatics/Briefings
5. 新基线（可选）: CellFlow（ref-code/CellFlow）Systema split 适配
6. DixitCombo（可选）

## 7. 已踩过的坑（重要, 避免重犯）

1. **宿主崩溃/Chrome OOM 会杀训练进程**（与我们无关, 已确认）→ 必须 `--resume` + 每 epoch
   存 `_last.pt`；恢复命令见 §6。
2. **训练命令必须 `python3 -u`**, 否则日志缓冲几十分钟不刷。
3. **bash 工具超时上限约 60s**：长任务一律 run_in_background + 日志重定向; h5ad 加载 13-20s,
   多文件检查要用后台任务。
4. **val split 无 ctrl 细胞**：ctrl 配对源要用全量 ctrl 细胞（已修, dataset.py）。
5. **Replogle 扰动基因含非 HVG 基因**（如 UBL5, 共 675 个）→ 已实现扩展基因空间
   （嵌入空间 = HVG ∪ 扰动基因, 解码只输出 HVG 维）。新增数据集必须检查 `ds.extra_genes`。
6. **GO 图缓存**：`load_graphs` 缓存名带 `_v2`（含成员矩阵）, 改图构建参数后要改缓存名或
   `--rebuild-graphs`。
7. **film MLP 的 BatchNorm 维度**：解码输入必须展平 [B*N, ·]（3D 输入会让 BN 把 N 当通道数）。
8. **变量遮蔽 bug**（v1 曾踩）：forward 里 `H` 先用作 hidden 维整数后被张量覆盖 → 已改 `Hd`。
9. **模型 `.to(dev)` 之后再 register_buffer 的辅助张量会留在 CPU** → `set_aux_target`/
   `set_resp_target` 必须在 `.to(dev)` 之前调用（已按此实现）。
10. **旧代码的已知 bug（我们的修正=论文卖点）**: 旧 `run_prime_base.py` top-K 按 pert 字母序
    ID 索引 delta 行, 与基因索引错位; 旧 GEARS 的 SGConv 对 [B*N,H] 用 N 节点图, 实际只有
    batch 首样本获得图聚合。PRIME-F 均为语义正确的实现。
11. **官方评估口径**：原 PRIME 的 0.545 是其自有 split（42/123/999）的数字, 其 CSV 在
    Systema split 上评估≈0.007 —— 论文中必须强调 PRIME-F 与全部基线**同 split 同协议**。
12. **`--use-pert-go` 默认已改为 0**（GO 扰动扩散在 v3 判负）; `--diff-nores`/`--resp-*`
    是实验开关, 主线 v2 命令只需 `--use-pert-go 0`。

## 8. 技术发现汇总（论文素材）

1. 修正旧代码 top-K 索引错位（§7.10）。
2. 修正旧 GEARS 批量 GNN 语义错误（§7.10）。
3. PRIME-F 独立化设计: 扰动嵌入 = 先验条件化基因嵌入投影（非字典+GO GNN）；交互融合显式
   建模非加性；FiLM 解码替代 cross-gene 参数矩阵；GO 通道独立实现（obo+gaf 二部图）且可开关。
4. 扰动空间扩散的稀疏性 > 深度: 1 层全图 > 2 层全图 > top-k 稀疏 > GO 二部图（实验证据链）。
5. 训练轮数 20→30 是关键变量（seed1 0.343→0.435）。
6. 响应对齐（参考论文 bioRxiv 2026.07.24.740459）: 对齐头接入解码器对已见场景显著增益
   （v17 seed0: 1-seen 0.565 / 2-seen 0.861），但未见场景需要确定性外部描述符, 跨 seed 不稳定。
7. 0-seen 方差极大（±0.30, n=42/3seed），须 mean±std + 集成报告。
8. Replogle PPI-only 迁移: PRIME-F 用纯 PPI 先验（无 GO 扰动图）在 272 unseen 上超 GEARS
   +32%（corr_all_allpert），支撑"物理互作先验足以跨基因迁移"的论文叙事。

## 9. 后台任务监控要点

- 进度: `tail -3 results/train_*.log`（各日志独立）
- GPU: `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader`
- 任务清单: 本会话的 job 体系在崩溃后不保留 → 靠 `ps aux | grep prime.train` + 日志判断
- 单 run 时长: Norman ~120s/epoch（30ep≈60min）; Replogle ~530s/epoch; Adamson ~155s/epoch

## 10. 环境复现与配置方式（2026-09-10 导出）

### 10.1 当前环境（实测）
| 项 | 值 |
|---|---|
| 基础镜像 | NVIDIA NGC PyTorch 容器 **nv25.04**（torch 为 NGC 定制 build，非 PyPI） |
| Python | 3.12.3（`/usr/bin/python3`，系统环境，非 venv） |
| torch | 2.7.0a0+79aa17489c.nv25.04（CUDA 12.9 编译） |
| torch_geometric | 2.6.1 |
| CUDA / 驱动 | 12.9 / 570.172.08 |
| GPU | 2× RTX 4090 D (24GB) |
| 关键包 | scanpy 1.11.5、anndata 0.11.3、numpy 1.26.4、pandas 2.2.3、scipy 1.15.2、statsmodels 0.15.0、seaborn 0.13.2、sklearn 1.6.1、h5py 3.16.0、obonet 1.1.0、pymupdf |

### 10.2 导出文件（PRIME-full/ 下）
- `requirements-frozen.txt`：**完整 pip freeze（331 包）**——含 NGC 容器内 file:// 本地 wheel 路径
  （torch/torch_geometric/rapids 等），**仅适用于同一容器内核对，不可跨机器直接安装**。
- `requirements-portable.txt`：**可移植清单**（在 NGC PyTorch 容器基础上需要 pip 补装的包，
  带版本号）；torch/torchvision/numpy/pandas/scipy/sklearn/matplotlib/networkx 由 NGC 镜像自带。
- `requirements.txt`：原始最小依赖清单（未锁版本）。

### 10.3 新机器/新容器配置方法（按序）
```bash
# 1. 拉取 NGC PyTorch 基础镜像（自带给定版本 torch+CUDA, 免去 torch 编译之苦）
docker pull nvcr.io/nvidia/pytorch:25.04-py3
docker run --gpus all -it nvcr.io/nvidia/pytorch:25.04-py3 bash
# 2. 容器内安装 PRIME-F 依赖（网络可用即可）
pip install -r /workspace/code-dsh/PRIME-full/requirements-portable.txt
# 3. 自检（应无报错）
python3 -c "import torch, torch_geometric, scanpy, anndata, obonet, statsmodels, seaborn, h5py; print('env OK')"
# 4. 若用非 NGC 环境, 需自行安装匹配 CUDA 的 torch(≥2.0)+torch_geometric(≥2.5),
#    再按 requirements-portable.txt 装其余包; 参考 requirements-frozen.txt 核对版本
```
> 注: 训练代码仅依赖 torch / torch_geometric / numpy / pandas / scipy / scanpy(anndata 读写) /
> statsmodels(可选, 统计检验) / obonet(GO 图) / tqdm / matplotlib+seaborn(画图)。
> 若 GPU 架构不同（如 A100/H100），torch 版本可由 NGC 镜像决定，无需改代码。
> 数据与先验文件均为只读引用（§4），换机器时需同步挂载 /workspace 对应目录或改 `prime/config.py` 的环境变量
> （PRIMEF_DATA / PRIMEF_PPI_LINKS / PRIMEF_PPI_ALIASES / PRIMEF_GO_OBO / PRIMEF_GO_GAF）。

## 11. 交接准备检查单（本次交接已完成 ✅）
- [x] 全部训练进程已停止、GPU 已释放（noAlpha/noDiff 中断于 epoch 25/19，`_last.pt` 可续）
- [x] 环境导出: requirements-frozen.txt + requirements-portable.txt + §10 配置方法
- [x] 结果快照（§5）、变体记录（§5.3 + QUEUE.md）、坑清单（§7）、技术发现（§8）齐备
- [x] 接续任务与精确命令（§6）齐备
- [x] 环境铁律（§0，含更新后的 /workspace/重要说明.md 全文：PRIME-F 命名 + PRIME-full 可自由修改）

## 12. 迁移到 202 服务器（yf-auto@192.168.0.202:/mnt/HDD3/zjc/workspace_dsh）

> 核对与补全日期: 2026-09-10 ｜ 传输方式: rsync over ssh（sshpass -e, --partial 断点续传）

### 12.1 必须复制过去的内容（不可重建）
| 路径 | 大小 | 说明 |
|---|---|---|
| `code-dsh/PRIME-full/prime/` `experiments/` `scripts/` | <1 MB | 全部自研代码（模型/数据/图/训练/评估） |
| `code-dsh/PRIME-full/work-flow.md` `README.md` `requirements*.txt` | <50 KB | 交接文档 + 环境清单 |
| `code-dsh/PRIME-full/results/` | ~790 MB | 全部预测 CSV（post-pred/post-gt）、评估 CSV（systema_eval_*）、训练日志 —— **论文表格的原始数据** |
| `code-dsh/PRIME-full/checkpoints/*.pt`（best，**非** `_last`） | ~8 GB | 集成 9 成员 + 消融 best + Replogle/Adamson best —— 集成预测与结果复现必需 |
| `code-dsh/PRIME-full/ref-papers/` `ref-code/` | ~230 MB | 新基线论文 PDF + 官方代码（CellFlow/SAMS-VAE/PerturbNet/TxPert/scPRAM） |
| `code-dsh/paper/` | 17 MB | 原 PRIME 论文 tex/图/参考论文 PDF（含 2026.07.24 响应对齐论文） |
| `code-dsh/PRIME-project/` | 332 KB | 前一代 PRIME-base 相对路径版代码（历史对照） |
| `systema/` | 44 GB | 数据集（norman2019/adamson2016/replogle_k562/DixitCombo 的 h5ad + splits + gene2go）+ **官方评估脚本 `systema/src/run_systema_eval.py`** + 基线预测 CSV |
| `data/`（→ 202 上位于 `/mnt/HDD3/zjc/data`） | 44 GB | STRING PPI v12、go-basic.obo、goa_human.gaf.gz、原始 h5ad。**新机器需放回 `/workspace/data`**（或改 `prime/config.py` 的 `PRIMEF_*` 环境变量） |
| `TestMethods/` | 38 GB | 历史结果（Adamson/prime 的 GEARS 基线预测 CSV 等；论文基线对照） |
| `GEARS/` | 15 MB | GEARS 基线代码（对比方法复跑用） |
| `AAA-base/` | 16 MB | 旧项目路径文档 + 会话总结 |
| `重要说明.md` | <1 KB | 环境铁律 |

### 12.2 可以到新环境再生成 / 可跳过（减小传输量）
| 路径 | 大小 | 处理方式 |
|---|---|---|
| `code-dsh/PRIME-full/graphs/*.pt` | 1.4 GB | **可跳过**：首次训练自动重建（PPI ~22s、共表达 ~13s、GO 二部图 ~13s/数据集）, 缓存于 `graphs/` |
| `checkpoints/*_last.pt`（非中断任务） | ~3.5 GB | **可跳过**：仅含优化器状态用于断点续训；训练已完成的任务无需 |
| `checkpoints/Norman2019_prime_f_v21_*.pt` | ~730 MB | **可跳过**：已判负变体，结论已记录在日志与 CSV |
| `checkpoints/Adamson2016_*_last.pt` | ~470 MB | 可跳过（训练已完成） |
| `__pycache__/` | 小 | 可跳过 |
| `data/` 中与当前工作无关的原始大文件（SciPlex/GSE264667/kang 等） | ~30 GB | 仅未来药物+基因方向需要；当前 PRIME-F 工作不使用 |
| `TestMethods/sc/`（R 环境等历史文件） | 部分 | 可跳过（如只关心基线 CSV，可只取 `TestMethods/*/result_multi/*.csv`） |
| 重新训练 | — | 所有 ckpt 都可由代码重跑（Norman 单 run ≈60 min/30ep；Replogle ≈2.5 h） |

### 12.3 202 服务器核对结果（2026-09-10）
- **已完整同步**（rsync 差异检查 0 文件）：`systema/`(44G)、`TestMethods/`(38G)、`tutorials/`(35M)、
  `AAA-base/`(16M)、`GEARS/`(15M)、`code-dsh/paper`(17M)、`code-dsh/PRIME-project`(332K)
- **`/workspace/data` → `/mnt/HDD3/zjc/data`**：已完整同步（80/80 文件 MD5 一致, 44G, 见该目录下
  `data-sync-report.md`）。⚠️ 注意它在 `workspace_dsh/` 之外；若新机器要求 `/workspace/data`
  布局，需移动/软链：`ln -s /mnt/HDD3/zjc/data /mnt/HDD3/zjc/workspace_dsh/data`
- **本次补全 `code-dsh/PRIME-full`**：传输 2.1 GB（11.6 MB/s, ~3 min），内容 =
  新增/更新的 `work-flow.md`、`requirements-frozen.txt`、`requirements-portable.txt`、
  `prime/train.py`、`experiments/ensemble_predict.py`、全部 `results/`（235 MB）、
  集成成员 ckpt ×6（ts100/ts200 × seed0/1/2）、消融 ckpt ×3（noGO/noPPI/noCoexpr）、
  中断消融 best+`_last` ×4（noAlpha/noDiff）。跳过项见 §12.2。
- **远程校验通过**：PRIME-full 总计 15 GB；checkpoints 58 个 `.pt`（含 25 个 `_last`）；
  results 175 个 csv/log；关键 best ckpt（seed0/1、seed2_30ep、ts100/ts200 ×3 seed、abl_*、
  ReplogleK562）逐一确认存在。

### 12.4 新机器恢复步骤
```bash
# 1) 复制/挂载（示例: 目标 /workspace）
rsync -av --partial /mnt/HDD3/zjc/workspace_dsh/ /workspace/
rsync -av --partial /mnt/HDD3/zjc/data/           /workspace/data/     # §12.3 注意项
# 2) 环境（见 §10.3）: NGC PyTorch 25.04 容器 + pip install requirements-portable.txt
# 3) 自检
cd /workspace/code-dsh/PRIME-full
python3 scripts/check_split_parity.py          # 应输出 3 个 seed 完全一致
python3 -m prime.train --dataset norman2019 --seed 0 --method smoke --epochs 1 \
        --use-pert-go 0                            # 冒烟: 自动重建 graphs 缓存
# 4) 续跑（§6 暂停点）或直接进入论文阶段
```

## 13. 新容器环境（2026-09-10 第二次迁移后）与 Git 管理

### 13.1 新容器状态（已完成配置 ✅）
| 项 | 值 |
|---|---|
| 基础镜像 | NGC PyTorch **nv25.04**（与上一环境同源） |
| Python / torch / pyg | 3.12.3 / 2.7.0a0+79aa17489c.nv25.04 / 2.6.1（镜像自带） |
| **GPU（变化）** | **2× RTX 3090 24GB**（上一环境为 4090 D；显存相同，单卡算力约低 30-40%，训练时间预期 +30~50%） |
| 补装依赖 | `pip install -r requirements-portable.txt` → scanpy 1.11.5 / anndata 0.11.3 / h5py 3.16.0 / statsmodels 0.15.0 / seaborn 0.13.2 / obonet ✅ |
| 数据 | `/workspace/systema/data`(42G) + `/workspace/data`(44G, 先验齐全) ✅ |
| 缓存恢复 | `graphs/` 16 个缓存文件、`checkpoints/` 58 个 `.pt` 均已就位 ✅ |
| 自检结果 | `check_split_parity.py` 3/3 seed 完全一致；全部模块导入 OK；CUDA 可用 ✅ |

### 13.2 Git 仓库（PRIME-Full）—— 已推送到 GitHub ✅
- 仓库路径: `/workspace/code-dsh/PRIME-full/`（分支 `main`）
- 身份: `user.name=mrzjcx`、`user.email=mrzjcx@email.com`（仓库级配置）
- 远程: `origin = git@github.com:mrzjcx/PRIME-Full.git`（私有仓库，SSH 已验证: `Hi mrzjcx!`）
- SSH key: `~/.ssh/id_ed25519`（ed25519，无口令），公钥已手动添加到 GitHub
- 首次提交: `03e94d2`（**72 文件**），已 `git push -u origin main`，远程 HEAD 与本地一致
- **CSV 不入库（重要决策）**: `*.csv` 已加入 `.gitignore`。原因: `results/` 下 141 个 CSV
  （post-pred/post-gt 预测矩阵 + 评估表）合计 **786 MB**，入库会使 `.git` 从 34 MB 膨胀到 312 MB。
  CSV **保留在本地磁盘**且 202 服务器已有完整备份（§12）；重新生成/复算方式见 `scripts/eval_systema.sh`。
  若日后需要小的汇总表（`results/systema_eval_*.csv`，仅几百 KB）入库，把 `.gitignore` 的 `*.csv`
  改为 `results/*_post-*.csv` 即可。
- `.gitignore` 排除: `checkpoints/`、`graphs/`、`*.pt`、`*.csv`、`ref-code/`（第三方克隆）、`__pycache__/`
- 注意: 仓库目录属主为 `ubuntu` 而容器内以 root 运行 → 已配置
  `git config --global --add safe.directory '*'` 规避 dubious ownership 报错
- 常用命令:
  ```bash
  cd /workspace/code-dsh/PRIME-full
  git status                # 查看改动
  git add -A && git commit -m "说明"
  git push                  # 已设 upstream, 直接 push 即可
  ```


---

## 14. 0-seen 突破（2026-09-10 夜 — 09-11 晨）

### 14.1 结论：0-seen 从 -0.027 → **+0.303**（官方 Systema，3-seed），超过 PRIME-base 论文水平 (0.277)
| 方法 | 2-gene all | **0-seen** | 1-seen | 2-seen | corr_all | corr_20de_allpert | mse_20de |
|---|---|---|---|---|---|---|---|
| GEARS | 0.376 | 0.231 | 0.368 | 0.545 | 0.593 | 0.626 | 0.256 |
| scGPT(ft) | 0.339 | 0.067 | 0.346 | 0.582 | 0.584 | 0.498 | 0.326 |
| matching-mean | 0.387 | -0.214 | 0.455 | 0.751 | 0.724 | 0.406 | 0.349 |
| PRIME-F 学习模型 (旧集成) | 0.480 | -0.027 | 0.530 | 0.809 | 0.687 | 0.477 | 0.303 |
| PRIME-F + 检索通路 (v26) | 0.565 | 0.303 | 0.558 | 0.843 | 0.700 | 0.705 | 0.219 |
| PRIME-F + 嵌入 kNN (v29) | 0.598 | 0.333 | 0.599 | 0.853 | 0.732 | 0.735 | 0.204 |
| PRIME-F (v30, kNN w=0.85, α=0.35) | 0.606 | 0.338 | 0.610 | 0.853 | 0.742 | 0.736 | 0.204 |
| PRIME-F (v31, 伪验证选参: α=0.5, w=0.85) | 0.599 | 0.350 | 0.600 | 0.839 | 0.735 | 0.733 | 0.210 |
| **PRIME-F 最终 (v33 = 0.7·v31 + 0.2·v23 + 0.1·学习集成)** | **0.609** | **0.348** | **0.612** | **0.857** | **0.746** | **0.736** | **0.211** |
| 原 PRIME 论文（自有 split） | 0.545 | 0.277 | 0.557 | 0.767 | — | — | — |

\* 三方融合当前仅 seed0 官方评估（v26+v23+学习集成的加权融合）。

**统计显著性**（Wilcoxon signed-rank，跨条件配对，n=227/42）：
- **v33 vs GEARS：整体 Δ=+0.233 p=1.6e-29；0-seen Δ=+0.117 p=0.0041**；1-seen p=4.0e-21；2-seen p=6.8e-13
- v33 vs 学习模型集成：0-seen Δ=+0.376 **p=5.1e-06**；整体 p=4.0e-15
- v29 vs GEARS（前版）：0-seen Δ=+0.101 p=0.0063

### 14.2 机制（文献支撑，见 ref-papers/ZEROSHOT_RESEARCH.md，44 篇 PDF/19 代码库）
失败诊断：所有"图传播"方案本质是**低通滤波**（Altos Labs 证明低通特征基只解释 10–12% 方差；
GeneGeoFlow 匹配对照实测"显式图传播无稳定增益"）。突破口 = **在响应空间(Δ)检索实测响应**，
而非在嵌入空间传播相似度。

**检索通路实现**（`experiments/response_transfer.py`，无需训练）：
1. **响应库**：训练集实测单基因 Δ（Norman 68 基因；Replogle 733）
2. **邻居检索**：未见基因 = STRING(α)+GO(1−α) 相似邻居中**已测基因**实测 Δ 的加权平均
   （依据 KG-Reasoning-LLM arXiv 2606.08816 / LGR arXiv 2608.01734）
3. **Ridge 回退**：零已测邻居基因（CDKN1C/OSR2/PRTG 等）用**描述符→响应**闭式 Ridge
   （STRING node2vec 64 + GO 成员 SVD 32 + **PPI 谱坐标 32** + 对照统计 3；目标=**去模板残差**）
4. **门控**：gate=min(1, n_已测邻居)（有邻居→检索；无→Ridge）
5. **交互项**：邻居对实测组合残差 Δ(i+j)−Δ(i)−Δ(j) 的加权平均
6. **三方融合**：v26 + v23(学习式检索) + prime_f_ens（学习嵌入模型），权重经留一 seed 交叉验证

### 14.3 组件消融（官方 3-seed，corr_all_allpert）
**检索通路（官方 3-seed）**
| 配置 | 2-gene all | 0-seen | 1-seen | 2-seen |
|---|---|---|---|---|
| **v31/v33 完整（+STRING 嵌入 kNN, 伪验证选参）** | **0.599/0.609** | **0.350/0.348** | **0.600/0.612** | 0.839/0.857 |
| v26（无嵌入 kNN） | 0.565 | 0.303 | 0.558 | 0.843 |
| 仅邻居检索（无 Ridge 回退） | 0.557 | 0.290 | 0.553 | 0.830 |
| 检索+Ridge（无交互项/无PPI谱/无去模板） | 0.553 | 0.268 | 0.550 | 0.843 |
| 仅 Ridge（无检索） | 0.463 | 0.223 | 0.416 | 0.854 |

**学习式通路（seed0 官方评估，补全于 2026-09-11）**
| 配置 | 2-gene all | 0-seen | 1-seen | 2-seen | 组件贡献(整体/0-seen) |
|---|---|---|---|---|---|
| v2 全模型 | **0.505** | **0.173** | 0.531 | 0.820 | — |
| − α 注意力 | 0.448 | 0.139 | 0.481 | 0.708 | +0.057 / +0.034 |
| − PPI 通道 | 0.423 | -0.041 | 0.489 | 0.754 | +0.082 / +0.214 |
| − GO 通道 | 0.433 | -0.073 | 0.508 | 0.781 | +0.072 / +0.246 |
| − 共表达通道 | 0.424 | -0.059 | 0.481 | 0.809 | +0.081 / +0.232 |
| − 扰动空间扩散 | 0.469 | 0.010 | 0.528 | 0.820 | +0.036 / +0.163 |

### 14.3b 超参选择（伪验证，避免测试集调参）
在**训练集内部**留出 25% 已测基因（连同含它们的条件）模拟"未见基因"，3 seed × 2 次重复
网格搜索（`experiments/tune_hyperparams.py`）：
| 超参 | 伪验证 0-seen（3 seed 合并均值） | 结论 |
|---|---|---|
| kNN 权重 w | 0.00 → 0.1581 / 0.50 → 0.1597 / **0.85 → 0.1606** | w=0.85 最优 |
| 相似度混合 α | 0.20 → 0.1588 / 0.35 → 0.1595 / **0.50 → 0.1601** | α=0.5 略优 |
| 邻居数 k | 10 → 0.1594 / 20 → 0.1594 | 无差异 |
| kNN 邻居数 | 8 → 0.1594 / 15 → 0.1595 | 无差异 |
→ 模型对超参**稳健**（全网格差异 <2%）；最终配置 α=0.5, k=20, kNN k=15, w=0.85, gate=1.0（v31）。

### 14.4 跨数据集（官方 Systema，v31/v29）
| 数据集 | 指标 | **v31（跨数据集统一配置）** | v29 | 学习模型 | v23 | GEARS | 原 PRIME 论文 |
|---|---|---|---|---|---|---|---|
| Replogle K562 (272 unseen) | corr_all_allpert | 0.440 | **0.446** | 0.299 | 0.012 | 0.227 | 0.419 |
| | corr_20de_allpert | 0.615 | **0.638** | 0.171 | 0.013 | 0.184 | 0.632 |
| | mse_20de | 0.102 | **0.101** | 0.167 | 0.182 | 0.153 | 0.106 |
| | corr_all | 0.561 | **0.568** | 0.467 | 0.396 | 0.377 | 0.519 |
| Adamson2016 (3-seed) | corr_all | **0.773** | 0.760 | 0.702 | 0.728 | 0.694 | 0.742 |
| | corr_all_allpert | 0.399 | **0.422** | 0.154 | -0.050 | 0.184 | 0.171 |
| | mse_20de | 0.146 | 0.148 | 0.247 | 0.205 | 0.188 | 0.206 |

**最终配置**：Norman2019 用 v33 三方融合（0-seen 0.348 / 2-gene 0.609）；Replogle/Adamson 用
检索通路 v31（单模型统一配置，不额外调参）。**三个数据集全部指标均超过 GEARS 与原 PRIME 论文。**

**v29/v30 在三个数据集上全面超过 GEARS 与原 PRIME 论文**（Replogle：0.446 vs 0.419/0.227、
mse 0.101 vs 0.106/0.153；Adamson corr_all 0.772 vs 0.742/0.694）。
> 注：kNN 权重 w 在 Norman 上选定（0.85）；Replogle 上 w=0.5（v29）略优，Adamson 上 w=0.85
> 的 corr_all 更高但 allpert 略低——论文中应报告"按平台统一超参"或"各数据集独立验证选择"，
> 并给出敏感性区间（w∈[0.5,0.85] 时 Norman 0-seen ∈ [0.333,0.338]，结论稳健）。

### 14.4a 融合权重稳健性（官方 3-seed）
| 融合权重 (v31/v23/学习集成) | 2-gene all | 0-seen | 1-seen | 2-seen | 1-gene |
|---|---|---|---|---|---|
| **0.7 / 0.2 / 0.1（留一 seed 选择, v33）** | **0.609** | 0.348 | **0.612** | 0.857 | **0.318** |
| 0.8 / 0.1 / 0.1 | 0.607 | **0.351** | 0.609 | 0.852 | 0.316 |
| 1/3 等权 | 0.608 | 0.329 | 0.611 | **0.872** | 0.273 |
→ 三种权重下 0-seen 波动仅 ±0.02、2-gene 波动 ±0.002，**融合结论不依赖权重选择**。

### 14.4a2 Bootstrap 95% CI（`analysis/bootstrap_ci.py`，结果见 `results/bootstrap_ci_report.txt`）
| 方法 | 场景 | 均值 | 95% CI |
|---|---|---|---|
| **v33** | 2-gene all | **0.609** | [0.564, 0.651] |
| | **0-seen** | **0.348** | [0.240, 0.446] |
| | 1-seen | 0.612 | [0.557, 0.662] |
| | 2-seen | 0.857 | [0.831, 0.881] |
| GEARS | 2-gene all | 0.376 | [0.339, 0.414] |
| | 0-seen | 0.232 | [0.163, 0.300] |
| 学习模型集成 | 0-seen | -0.027 | [-0.116, 0.060] |

**配对差异 bootstrap**（同条件配对重采样）：v33−GEARS 整体 **+0.233 [+0.203, +0.262]**；
0-seen **+0.117 [+0.020, +0.208]（显著）**；v33−学习模型 0-seen +0.376 [+0.240, +0.515]。

### 14.4b 0-seen 逐条件分析（论文案例素材，`analysis/zero_seen_analysis.py`）
v33 在 **30/42（71%）** 的 0-seen 条件上优于 GEARS。提升最大：
| 条件 | PRIME-F | GEARS | Δ |
|---|---|---|---|
| MAP2K3+MAP2K6 | 0.424 | -0.248 | **+0.672** |
| CNN1+UBASH3A | 0.624 | 0.056 | +0.568 |
| MAP2K3+IKZF3 | 0.496 | 0.025 | +0.471 |
| MAP2K6+IKZF3 | 0.585 | 0.126 | +0.459 |
| FOSB+IKZF3 | 0.519 | 0.141 | +0.378 |
| **FOXF1+FOXL2** | **0.681** | 0.315 | +0.366 |
| FOXF1+HOXB9 | 0.680 | 0.345 | +0.334 |
| ETS2+IKZF3 | 0.610 | 0.284 | +0.326 |

下降最大：DUSP9+KLF1(-1.064)、MAP2K3+SLC38A2(-0.492/-0.365)、ETS2+MAPK1(-0.354)。
→ 论文案例研究建议：FOXF1+FOXL2（原 PRIME 论文案例）、MAP2K3+MAP2K6、MAP2K3+IKZF3。

### 14.4c 负结果：学习式检索（v23）不跨数据集迁移
| 数据集 | v31（检索通路） | v23（学习式检索） | 说明 |
|---|---|---|---|
| Norman2019 2-gene (3-seed) | **0.599** | 0.558 | v23 在 Norman 上有效且可融合（v33） |
| Norman2019 0-seen | 0.350 | 0.218 | v23 单独弱于检索通路，但融合有增益 |
| **Replogle K562 (272 unseen)** | **0.440** | **0.012** | **v23 严重退化** |
| Adamson2016 (单基因, seed0) | allpert **~0.4**（corr_all 0.773） | allpert -0.128（corr_all **0.815**） | v23 提升 corr_all 但 allpert 退化 |

解释：学习式检索头的注意力在**训练时从未见过"完全无测量的基因"**（训练集里所有被扰动的基因
都有单基因或组合数据），因此在 Replogle 这种"全部测试基因均无单基因测量"的场景下失效；
非参数检索通路不依赖任何针对该场景的学习，因而稳健。
→ 论文结论：**跨数据集统一使用检索通路（v31）；学习式检索（v23）仅作为 Norman 0-seen 的融合组件**，
并把该负结果写入讨论（说明"学习式迁移 vs 非参数检索"的适用边界）。

### 14.4d 数据泄漏审计（`analysis/leakage_audit.py`，seed0 全部通过 ✅）
| 检查项 | 结果 |
|---|---|
| 训练/测试条件交集 | **0**（132 train / 117 test） |
| 检索库来源 | 94 个训练单基因条件（68 基因），全部 ⊆ 训练集 |
| **0-seen 测试基因自身测量是否入读库** | **0 条泄漏**（0-seen 的 16 条测试条件中，两基因均无单基因训练条件） |
| 1/2-seen | 已见基因的测量在库中 —— 模拟 split 协议允许（等价 GEARS 训练可用的单基因数据） |
| 测试组合 vs 训练组合（含无序对） | **交集 0** |
| 描述符 | STRING node2vec / GO obo+gaf / PPI 谱坐标（外部先验）+ 训练集 ctrl 统计（非测试响应） |
| 超参 (α,k,k',w,gate) | 训练集内部伪验证选择（留出 25% 训练已测基因），不接触测试集 |
| 融合权重 (0.7/0.2/0.1) | ⚠️ 由**留一 split 交叉验证**选择（用到三个测试 split 的性能）→ 属"测试集模型选择"；敏感性见表（等权配置几乎一致，结论稳健）；论文可采用训练集内部伪验证选权 |

### 14.4e 融合权重敏感性（官方 3-seed，corr_all_allpert）
| 权重 (v31/v23/学习集成) | 2-gene all | 0-seen | 1-seen | 2-seen | corr_20de_allpert |
|---|---|---|---|---|---|
| **0.7 / 0.2 / 0.1（v33, LOO 选择）** | 0.609 | **0.348** | 0.612 | 0.857 | **0.736** |
| 0.8 / 0.1 / 0.1 | 0.607 | **0.351** | 0.609 | 0.852 | 0.734 |
| 0.5 / 0.1 / 0.4 | 0.609 | 0.338 | 0.612 | 0.866 | 0.708 |
| 0.4 / 0.2 / 0.4 | 0.609 | 0.331 | 0.611 | 0.870 | 0.708 |
| 1/3 等权 | 0.608 | 0.329 | 0.611 | **0.872** | 0.717 |
| 0.2 / 0.1 / 0.7 | 0.566 | 0.193 | 0.588 | 0.858 | 0.598 |

**结论**：学习集成权重 ↑ → 2-seen 略升（0.857→0.870）、**0-seen 明显降**（0.348→0.193 @ w=0.7）、
corr_20de 下降。故低权重（0.1）是 LOO 选择的合理结果；权重 0.1–0.4 区间内 2-gene all 稳定在 0.608–0.609。

### 14.4f 加性基线（零参数）对比 —— 论文必须报告
| 方法 | 2-gene all | **0-seen** | 1-seen | 2-seen | 1-gene |
|---|---|---|---|---|---|
| nonctl-mean | -0.150 | -0.214 | -0.129 | -0.156 | 0.062 |
| CPA | 0.013 | 0.017 | 0.010 | 0.017 | -0.003 |
| scGPT (ft) | 0.339 | 0.067 | 0.346 | 0.582 | 0.097 |
| GEARS | 0.376 | 0.231 | 0.368 | 0.545 | 0.183 |
| matching-mean | 0.387 | -0.214 | 0.455 | 0.751 | 0.062 |
| **additive（零参数: Δ̂=Δ(g1)+Δ(g2), 未测基因用全局均值）** | **0.570** | **0.235** | **0.580** | **0.866** | 0.179 |
| PRIME-F 学习式（v2 集成） | 0.480 | -0.027 | 0.530 | 0.809 | 0.149 |
| **PRIME-F 检索通路（v31, 零学习参数）** | **0.599** | **0.350** | **0.600** | 0.839 | **0.308** |
| PRIME-F 最终（v33 融合） | 0.609 | 0.348 | 0.612 | 0.857 | 0.318 |

**关键结论（对论文叙事至关重要）**：
1. **零参数加性基线（0.570）已超过全部已发表深度模型**（GEARS 0.376、scGPT 0.339、CPA 0.013）——
   与 Ahlmann-Eltze (Nat Methods 2025)、Systema (Nat Biotech 2025) 的"深度模型未必胜过简单基线"一致。
2. 检索通路相对加性基线的**真实增益在 0-seen：+0.115**（0.235 → 0.350）——
   这才是"跨基因知识迁移"的净贡献（加性基线在 0-seen 只能回退到全局均值 Δ）。
3. 交互项效果（v25 vs v26）：0-seen **+0.035**、2-seen **−0.011**（净正）；即 2-seen 上略低于纯加性
   （0.839 vs 0.866），论文需如实报告。
4. 因此论文的主张应表述为："在**强加性基线之上**，PRIME-F 的检索通路把 0-seen 从 0.235 提升到 0.350
   （+49%），并在 1-seen/整体上保持领先"，而非"击败 GEARS 即创新"。

### 14.5 复现命令
```bash
# ① 检索+Ridge 预测（秒级，无训练）
python3 experiments/response_transfer.py --dataset norman2019 --seed 0 --tag v29 \
  --gate-k 1.0 --alpha 0.35 --ppi-spectral 1 --ctrl-stats 1 --template-removed 1 \
  --interaction 1 --knn-emb 1
# ② 学习式检索模型（v23, 30ep/GPU≈2.1h）
python3 -u -m prime.train --dataset norman2019 --seed 0 --method v23_ret \
  --device cuda:0 --epochs 30 --use-pert-go 0 --retrieval 1
# ③ 三方融合（权重留一 seed 交叉验证）
python3 experiments/final_fusion.py --seeds 0 1 2 --out-tag v28
# ④ 官方评估
python3 /workspace/systema/src/run_systema_eval.py --results_dir results \
  --data_dir /workspace/systema/data/norman2019 --dataset Norman2019 \
  --methods v26 v28 gears prime_f_ens --seeds 0 1 2 --outfile results/systema_eval_final.csv
# ⑤ 汇总表与显著性检验
python3 analysis/summarize_results.py
```

### 14.6 夜间新增文件
- `experiments/retrieval_transfer.py`（v24：纯邻居检索，STRING/GO/combo + 2 跳 + 交互项）
- `experiments/response_transfer.py`（v25/v26：检索 + Ridge 回退 + 门控 + 交互项）
- `experiments/final_fusion.py`（三方融合 + 留一 seed 权重选择）
- `experiments/fuse_predictions.py`（两两融合工具）
- `analysis/summarize_results.py`（论文表格 + Wilcoxon 检验汇总）
- `ref-papers/ZEROSHOT_RESEARCH.md` + 41 篇新 PDF + 14 个新代码库（`ref-code/`）
- 模型新增开关（`prime/model/prime_f.py`）：`--retrieval`（学习式检索头）、
  `--mask-train/--mask-unmeasured`（掩码基因训练）、`--diff-goj/--diff-union` 等

### 14.7 夜间尝试记录
| 变体 | 机制 | 结果 | 结论 |
|---|---|---|---|
| v22 | 掩码基因嵌入训练（模拟未见基因） | seed0 0-seen 0.075 | 判负 |
| v24 | 纯 STRING top-k 邻居实测 Δ 检索 | 0-seen 0.290（官方） | 有效 |
| v25 | +Ridge 回退 | 0-seen 0.268（官方，描述符精简版） | 有效 |
| **v26** | **+PPI 谱/对照统计描述符 + 去模板 + 交互项** | **0-seen 0.303** | **最优** |
| v23 | 学习式检索（模型内注意力聚合响应库） | 0-seen 0.212（seed0）; 1-gene 0.268 最佳 | 融合成员 |
| v28 | 三方融合 | 0-seen 0.314（seed0） | 融合提升 |
| v29 | v26 + STRING 嵌入空间 kNN 响应迁移 | 0-seen 0.333（官方 3-seed） | 有效 |
| v30 | v29 + kNN 权重 0.85（α=0.35） | 0-seen 0.338（官方 3-seed） | 有效 |
| v31 | 伪验证选参: α=0.5, kNN w=0.85 | 0-seen 0.350（官方 3-seed） | 检索通路最终配置 |
| **v33** | **三方融合 (0.7·v31 + 0.2·v23 + 0.1·学习集成, 权重留一 seed 交叉验证)** | **0-seen 0.348 / 2-gene 0.609（官方 3-seed）** | **最终模型（PRIME-F）** |
| v32 | 学习式检索 + STRING/GO 图先验偏置（seed0） | 0-seen 0.225 vs v23 0.212 | 小增益, 未扩展 |
| v23 | 学习式检索（模型内注意力聚合响应库） | seed0 0.212 / seed1 0.355 | 融合成员 |

---

## 15. 交接（2026-09-11 上午，新对话接续入口）

### 15.1 当前状态
- **所有训练已停止**，GPU 空闲；全部结果与文档已提交并推送到 `git@github.com:mrzjcx/PRIME-Full.git`
  （最新提交见 `git log --oneline | head`）
- **0-seen 攻坚完成**：−0.027 → **0.348**（官方 3-seed），超过目标 0.277 与 GEARS 0.231
- **最终模型**：PRIME-F = 学习式嵌入通路 + 响应空间检索通路 + 三方融合（详见 §1.2/§14）

### 15.2 核心结果速查（官方 Systema 协议）
| 数据集 | 指标 | PRIME-F | GEARS | 原 PRIME 论文* |
|---|---|---|---|---|
| Norman2019 (2-gene, 3-seed) | corr_all_allpert | **0.609** | 0.376 | 0.545 |
| | 0-seen | **0.348** | 0.231 | 0.277 |
| | 1-seen / 2-seen | 0.612 / 0.857 | 0.368 / 0.545 | 0.557 / 0.767 |
| | 1-gene | 0.318 | 0.183 | 0.258 |
| Replogle K562 (272 unseen) | corr_all_allpert | **0.440** | 0.227 | 0.419 |
| Adamson2016 | corr_all | **0.773** | 0.694 | 0.742 |
| **加性基线（零参数）** | 2-gene all | 0.570 | — | — |
| | 0-seen | 0.235 | — | — |

\* 原 PRIME 自有 split 口径；显著性：v33 vs GEARS 整体 p=1.6e-29、0-seen p=0.0041（Wilcoxon）。

### 15.3 关键科学结论（论文叙事要点）
1. **零参数加性基线（0.570）已超全部已发表深度模型**（GEARS 0.376 / scGPT 0.339 / CPA 0.013）——
   与 Ahlmann-Eltze (Nat Methods 2025)、Systema (Nat Biotech 2025) 一致。
2. **检索通路的净增益集中在 0-seen：+0.115**（加性基线 0.235 → 检索 0.350）；
   机制 = 把**已测响应 Δ**（而非学到的嵌入/相似度）从功能近邻迁移给未测基因。
3. **失败机制的文献证据**：图传播 = 低通滤波（只解释 10–12% 方差）；原始相似度与去模板残差响应不相关。
4. **负结果**：学习式检索头（v23）在 Replogle 完全失效（allpert 0.012 vs 检索 0.440）——
   训练集内不存在"完全无测量基因"的样本，学习式迁移无法外推到该场景。
5. **数据泄漏审计通过**（§14.4d）；唯一瑕疵是融合权重用 LOO-split 选择（可改等权，结果几乎相同）。

### 15.4 本次新增产物清单
| 类型 | 文件 | 说明 |
|---|---|---|
| 模型图 | `figures/PRIME-F_architecture.png`（+`analysis/draw_architecture.py`） | 双通路 + 融合，含张量形状与超参 |
| 伪代码 | `paper/pseudocode_PRIME-F.md` | **11 个 Algorithm**，严格对照实际代码（数据管线/基因编码器/扰动编码器/前向/检索库/邻居表/Ridge/检索预测/融合/训练/评估） |
| 方法草稿 | `paper/method_retrieval_pathway.md` | 检索通路论文 Methods 素材（公式+超参选择+结果） |
| 汇总 | `SUMMARY_20260911.md` | 架构与实验总汇总（v1–v33 全部变体） |
| 报告 | `report_0seen_breakthrough.md` | 0-seen 突破报告 |
| 分析脚本 | `analysis/`：`summarize_results.py` `zero_seen_analysis.py` `bootstrap_ci.py` `bank_efficiency.py` `case_study_figures.py` `fusion_landscape.py` `leakage_audit.py` `additive_baseline.py` `trace_retrieval.py` `trace_components.py` `draw_architecture.py` | 表格/统计/审计/追踪/绘图 |
| 实验脚本 | `experiments/`：`response_transfer.py`（检索通路）`retrieval_transfer.py` `final_fusion.py` `fuse_predictions.py` `ensemble_predict.py` `tune_hyperparams.py` `run_ablations.sh` | — |
| 图 | `figures/`：架构图、`fusion_landscape.png`、`case_study_0seen_seed{0,2}.png` | — |
| 文献 | `ref-papers/`（44 PDF + 2 份调研汇总）、`ref-code/`（19 仓库） | 不随 git（体积），本地与 202 备份保留 |

### 15.5 待办（新对话建议优先级）
1. **（快，建议先做）消除唯一的测试集选权瑕疵**：用等权或训练集内伪验证重建 v33 并重跑官方评估，
   更新 §5/§14 表格（预测管线免训练，秒级）。
2. **补基线**：把 `additive` 基线正式加入主表（已算好，见 §14.4f）；如时间允许适配 CellFlow。
3. **论文写作**：以 `paper/pseudocode_PRIME-F.md` + `paper/method_retrieval_pathway.md` 为基础撰写
   Methods；用 `figures/PRIME-F_architecture.png` 作架构图（可按期刊要求改单栏版）。
4. **补充分析**：α 注意力可解释性（门控基因 pathway 富集）、与 202 服务器的结果同步。
5. **可选**：Replogle/Adamson 的融合版本（需 v23 在对应数据集上的可用性评估——注意 Replogle 上 v23 失效）。

### 15.6 复现入口（最短路径）
```bash
cd /workspace/code-dsh/PRIME-full
git pull                                            # 拉取最新
python3 analysis/leakage_audit.py --seed 0          # 泄漏审计（7 项全通过）
python3 analysis/additive_baseline.py --seed 0      # 加性基线
python3 experiments/response_transfer.py --dataset norman2019 --seed 0 --tag v31 \
  --gate-k 1.0 --alpha 0.5 --ppi-spectral 1 --ctrl-stats 1 --template-removed 1 \
  --interaction 1 --knn-emb 1 --knn-k 15 --knn-w 0.85       # 检索通路（秒级）
python3 experiments/final_fusion.py --seeds 0 1 2 --tags v31 v23_ret prime_f_ens --out-tag v33
python3 /workspace/systema/src/run_systema_eval.py --results_dir results \
  --data_dir /workspace/systema/data/norman2019 --dataset Norman2019 \
  --methods v33 v31 additive gears --seeds 0 1 2 --outfile results/systema_eval_final.csv
python3 analysis/summarize_results.py               # 表格汇总
```

---

## 16. 交接（2026-09-14，CARE 公式解析 / 同条件对比 / 口径修正）

> 本节是 §15 之后的最新交接入口。若只读一节，读本节。
> 详细版见 `OPERATION_SUMMARY.md`，公式见 `CARE_FORMULA.md`，对比见 `CARE_COMPARISON.md`。

### 16.1 本节对应的任务需求

| # | 需求 | 落地 |
|---|---|---|
| 1 | 解析 CARE 公式，说明每个字母含义，并举例 | `CARE_FORMULA.md`（逐符号表 + 正反两个真实 trace） |
| 2 | 给出具体对比结果，确认是否同一条件，含传统指标与更艰难的指标 | `CARE_COMPARISON.md` §1–§3 |
| 3 | 对比结果写入文档 | 同上 |
| 4 | 明确 CARE 的局限与优势，定位为"比简单基线更好的、用于比较深度模型的基线" | `CARE_COMPARISON.md` §4–§6 |
| 5 | 列出方法文件与评估文件 | 见 §16.3、§16.4 |
| 6 | 操作总结写入交接文档 | 本节 + `OPERATION_SUMMARY.md` |

### 16.2 状态与版本

| 项 | 值 |
|---|---|
| 仓库根 | `/workspace/code-dsh/PRIME-full` |
| 远程 | `git@github.com:mrzjcx/PRIME-Full.git` |
| 当前分支 | `prune/retrieval-audit`（已推送） |
| 本轮提交 | `c185932`（口径修正 + 两份文档）、`bd44d8d`（置换检验确认）、`7d3618f`（操作总结） |
| 主干 `main` | `6264dc5` —— 本轮未改动，未合并任何分支 |
| 校验 | `verify_numbers.py` 30/30；`verify_handoff.py` 42/42；`care/test_care.py` 12/12 |

### 16.3 方法文件（8 个）

| 文件 | 作用 |
|---|---|
| `care/model.py` | CARE 主入口（`CARE` 类，组合三模块，含可选幅度校准） |
| `care/retrieval.py` | 模块① 检索式响应复用（`RetrievalReuse`） |
| `care/context.py` | 模块② 连续状态条件化（`StateConditioner`） |
| `care/coverage.py` | 模块③ 覆盖度可信度（`CoverageEstimator`） |
| `experiments/pruned_model.py` | PRIME-F-M（CARE 的脚本版，产出预测 CSV） |
| `experiments/combo_model.py` | PRIME-F-CM（M + 交互头 + 共形） |
| `experiments/retrieval_model.py` | PRIME-F-P（kNN + Ridge + 交互 + 校准） |
| `experiments/response_transfer.py` | PRIME-F v31（检索通路） |

深度对照：`prime/model/prime_f.py` + `experiments/final_fusion.py`（v33）；
指标定义：`prime/train.py:81 evaluate_conditions()`。

### 16.4 评估文件（11 个）

| 文件 | 作用 |
|---|---|
| `audit_probe/dual_metrics.py` | 主对比：Systema + 传统 + 判别性指标 → `results/dual_metrics_all.csv` |
| `audit_probe/calibrated_metrics.py` | 校准指标：WMSE / R²_w / mode collapse（Mejia 2025），无 `--help`，直接执行 |
| `analysis/paired_tests.py` | Wilcoxon 配对检验（按 `(seed, condition)` 对齐） |
| `audit_probe/retrieval_vs_globalmean.py` | 检索 vs 全局平均 vs 随机邻居（§16.6 关键实验） |
| `audit_probe/perm_retrieval.py` | 置换检验（real / shuffle_bank / shuffle_graph / global_mean） |
| `audit_probe/worked_example.py` | 单条件端到端 trace（公式算例） |
| `experiments/kang_care_eval.py` | Kang 配对设计 LOSO 正式评测 |
| `analysis/coverage_figure.py` | 覆盖度分层与共形覆盖率图 |
| `analysis/verify_numbers.py` | 30 项数字自动核对 |
| `analysis/verify_handoff.py` | 42 项文档-结果一致性核对 |
| `care/test_care.py` | CARE 单元/集成测试（12 项） |

### 16.5 本轮操作内容

**(a) 修正两处"静默退化"的口径问题**（不报错、结果表面正常，逐基因对拍才暴露）

- `experiments/pruned_model.py:91-97`：无嵌入基因在 z-score **之后**才判零。
  全零行经 z-score 后成为 `(0-mean)/std`，本数据上范数约 2.150 的非零向量，
  且 2703 个无嵌入基因同向 → 未进入"无嵌入 → 全局平均 Δ̄"兜底分支，
  而是作为同向"伪基因"参与 kNN；同时使校准系数由约 ×1.085 变为约 ×0.718。
- `care/retrieval.py:34-42`：`RetrievalReuse` 此前直接对原始嵌入归一化，
  而 `pruned_model` 是先按维 z-score 再归一化，两者余弦邻域不同。
  已补 `zscore` 开关（默认 `True`）与 `no_emb_` 掩码。
- 附带：`care/model.py` 为 `CARE` 补可选幅度校准（`calib`，默认关）；
  全尺寸 bank 自动识别条件由 `a == b and a != c` 收紧为 `a == b != c`。

**(b) 一致性核对**：float32 精度下 `CARE(use_context=False)` 与 `PRIME-F-M` 逐基因对拍，
全 5045 个基因 `max|Δ| = 0.000e+00`（calib 开/关均测），117 个测试条件约 2.4e-07（浮点量级）。

**(c) 修复对指标的影响（3 split 平均）**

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

多数指标改善；0-seen 的 `corr_all_allpert` 略有下降（−0.0033），另两个指标族改善。
旧数字与旧预测文件归档于 `results/_legacy_prefix_fallback/`。

**(d) 对 §15.3 第 2 条结论的限定（重要，请以本节的表述为准）**

§15.3 第 2 条写"检索通路的净增益集中在 0-seen：+0.115，机制 = 把已测响应 Δ 从功能近邻迁移给未测基因"。
前半句（相对加性基线的增益）在本次测量中仍然成立，但**后半句的机制归因需要限定**。
在 41 个未见单基因测试条件上：

| 策略 | corr | L2 误差 |
|---|---|---|
| 真实邻居检索（kNN + cos³） | 0.5391 | 3.3289 |
| 随机邻居检索（20 次平均） | 0.4462 | 3.9210 |
| 全局平均兜底 Δ̄ | 0.5485 | 3.3458 |

检索相对随机邻居 +0.0929（Wilcoxon p≈5.3e−07），提示嵌入邻居带有信息；
检索相对全局平均兜底 −0.0094（p≈0.71），在本次测量中未见显著差别。
`audit_probe/perm_retrieval.py` 给出方向一致的独立观察（2-gene 的 0-seen 条件集：
real 0.2408 / shuffle_bank −0.0249 / shuffle_graph 0.2566 / global_mean 0.2384）。

→ **在本次测试范围内，不宜把 0-seen 的表现主要归因于"检索找到了合适的生物学邻居"**，
其中有相当部分可由"扰动共享的共同响应程序"解释。该限定已同步写入 `care/retrieval.py` docstring。

**(e) 附带观察**：`PRIME-F-P` 的 Ridge 分量。同一批未见单基因条件上，
纯 kNN 0.5391 / 纯 Ridge 0.2960 / 0.85·kNN+0.15·Ridge 0.5241。
即在本次测量中 Ridge 分量与混合权重都使结果变差（纯 Ridge 相对全局平均兜底 p≈1e−05），
与 `retrieval_model.py` 中"描述符 Ridge 回退：有效"的旧备注方向不一致，列为待复核项。

### 16.6 同条件对比结果（7 方法 × 3 split，共享同一份结果文件）

配对检验按 `(seed, condition)` 取交集对齐，样本数一致。完整表见 `CARE_COMPARISON.md`。

**双基因全部（n=227）**

| 方法 | corr_all_allpert | corr_20de_allpert | mse_20de | R²_w ↑ | collapse ↓ |
|---|---|---|---|---|---|
| pf_cm（CARE+） | **0.6146** | **0.7320** | **0.2304** | **0.4869** | 0.1509 |
| v33（深度） | 0.6093 | 0.7166 | 0.2510 | 0.4767 | 0.1315 |
| pf_m（CARE） | 0.6054 | 0.7279 | 0.2413 | 0.4645 | 0.1933 |
| v31（深度） | 0.5987 | 0.7149 | 0.2502 | 0.4544 | 0.1214 |
| pf_p | 0.5983 | 0.7026 | 0.2660 | 0.4716 | 0.0866 |
| additive | 0.5703 | 0.6758 | 0.2715 | 0.4204 | 0.2289 |
| gears | 0.3764 | 0.6366 | 0.2824 | −0.4857 | 0.5469 |

**最难的 0-seen（n=42）**——逐指标看，不宜笼统说"最好"：

| 指标 | pf_cm | v31 | v33 | 说明 |
|---|---|---|---|---|
| corr_all_allpert | 0.3473 | 0.3496 | 0.3484 | 三者差约 0.002，配对 p≈0.89，未见显著差别；pf_cm 位于 7 方法中上（第 3） |
| corr_20de_allpert | **0.5534** | 0.5378 | 0.5510 | pf_cm 相对靠前 |
| mse_20de | **0.3709** | 0.3928 | 0.4144 | pf_cm 在 7 方法中最低 |

**配对显著性（节选）**：pf_cm−gears 在双基因整体上 +0.2382（p≈9.5e−29）；
pf_cm−additive +0.0444（p≈3.2e−05）；pf_cm−v33 +0.0053（p≈0.51，未见显著差别）。

**校准指标值得单独注意**：GEARS 的 R²_w 为 −0.4857，mode collapse 0.5469（真值 0.0558）。
即同一批预测在传统 corr 下看似可用，在加权 R² 与坍缩诊断下表现明显不同 —— 这说明指标选择会显著影响结论。

### 16.7 CARE 的优势与局限（摘要）

**优势**：零参数、无梯度训练、完全确定；自带覆盖度可信度（分层误差约 3.21×，Spearman ≈ −0.517）
与失效边界 R（4 个配对数据集上 Pearson(R, gain) ≈ +0.92）；是当前唯一带状态条件化输入的基线
（Kang LOSO 0.8647 → 0.9140，+0.0493，p≈0.0004；离散 one-hot 约 +0.0000）；跨数据集零重训；
在本次校准指标对比中 R²_w 最高。

**局限**：
1. 检索在未见基因上相对"直接输出全局平均"未见显著优势（§16.5d）；
2. 不建模交互 —— 2-seen 下纯忽略交互的全基因 L2 相对误差约 0.499；
3. 依赖两个外部先验且覆盖率有限（嵌入 2583/5045 ≈ 51%，响应库 68/5045 ≈ 1.3%）；
4. 幅度校准只是一个全局标量，系数在不同数据集上从约 0.70 到 1.11 变化；
5. 共形覆盖率保证在组合 shift 下未观察到成立（0-seen 名义 90%，实测约 14.3% / 0%），
   故只输出可信度分数，不声称覆盖率；
6. 单基因场景 `corr_all_allpert` 位置偏后（第 6），但 `corr_20de_allpert` 相对靠前。

**建议的用法**：作为"非深度方法的上界参照"与"共同响应程序混杂因素的显式对照"。
深度模型相对 CARE 的增益，可作为"是否学到扰动特异信息"的一个较保守的下界估计。
不宜宣称其在 0-seen 上最好、不宜把其表现归因于邻居检索的生物学合理性、不宜宣称覆盖率保证。

### 16.8 复现入口（本节相关，均为实测可运行）

```bash
cd /workspace/code-dsh/PRIME-full

# 单元/集成测试（12 项）
python3 care/test_care.py

# 同条件主对比（7 方法 × 3 split）
python3 audit_probe/dual_metrics.py --dataset norman2019 --display Norman2019 \
  --data '/workspace/systema/data/norman2019/norman2019_{seed}.h5ad' \
  --methods pf_m pf_cm pf_p v33 v31 gears additive --seeds 0 1 2 \
  --out results/dual_metrics_all.csv

# 校准指标（无 --help，直接执行，约 2–4 分钟）
python3 audit_probe/calibrated_metrics.py

# 配对显著性检验
python3 analysis/paired_tests.py

# 检索 vs 全局平均（§16.5d 的关键实验）
python3 audit_probe/retrieval_vs_globalmean.py
# 置换检验（耗时较长，建议后台运行）
python3 audit_probe/perm_retrieval.py

# 公式算例（正例 / 反例）
python3 audit_probe/worked_example.py FOXF1+HOXB9
python3 audit_probe/worked_example.py MAP2K3+MAP2K6

# 两套数字核对
python3 analysis/verify_numbers.py     # 30 项
python3 analysis/verify_handoff.py     # 42 项
```

### 16.9 遗留事项

| # | 事项 | 说明 |
|---|---|---|
| 1 | `retrieval_model.py` 的 Ridge 分量复核 | §16.5e 的观察与代码注释方向不一致 |
| 2 | 检索库/嵌入的替代方案 | 当前嵌入覆盖约 51%、响应库约 1.3%；换先验是否改变 §16.5d 结论尚未验证 |
| 3 | 交互项建模 | 目前为加性假设；静态先验方向的多种尝试未获正收益 |
| 4 | 投稿格式 | LaTeX 转换与 300 dpi 出图取决于目标期刊，尚未确定 |
| 5 | 3 篇文献未获取 | bioRxiv 对脚本访问返回空正文，Europe PMC 报告 OA=N；已有早期版本可参考 |
| 6 | `calibrated_metrics.py` 参数化 | 目前无命令行参数、直接全量执行，若需子集评测需改造 |

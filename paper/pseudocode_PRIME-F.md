# PRIME-F 伪代码（严格对照实际代码）

> **文档结构（2026-09-11 更新）**
> * **附录 B = 当前最终主模型 PRIME-F-M**（3 模块：响应库 + 嵌入 kNN + 幅度校准）——
>   对应 `experiments/pruned_model.py`。**这是综合最优 + 结构最简的版本，论文方法学应以此为准。**
> * **附录 A = 上一版 PRIME-F-P**（7 模块，含 Ridge 回退与交互项；实测这两者在剪枝模型中**从未生效**）——
>   对应 `experiments/retrieval_model.py`，保留作为剪枝过程的中间记录与消融对照。
> * **Algorithm 1–11 = 学习式通路 PRIME-F**（GNN 嵌入 + α 门控 + FiLM 解码 + 三方融合）——
>   对应 `prime/model/prime_f.py` 等。该通路在 0-seen 上为负贡献、融合权重仅 0.1，
>   审计后已**整条剪除**（见 `PRUNE_REPORT.md`）；此处保留作为**消融对照与历史记录**，
>   文档中标注为「[已剪除]」。
>
> 对应代码：`experiments/pruned_model.py`（**当前最终主模型**）、`experiments/retrieval_model.py`（上一版剪枝）、`prime/model/prime_f.py`（[已剪除] 学习式通路）、
> `experiments/response_transfer.py`（[对照] 含图邻居的检索通路）、`experiments/final_fusion.py`（[已剪除] 融合）、
> `prime/train.py`（[已剪除] 训练入口）、`prime/data/dataset.py`（**仍在用** 数据管线）
> 记号：$N$ 嵌入空间基因数（Norman 5045 / Replogle 5675）；$N_o$ 输出基因数（=HVG 数）；
> $H{=}64$ 隐藏维；$K{=}100$ α 的 top-K；$B$ batch size（32）；$\mathcal{M}$ 训练集已测单基因集合。

## 0. 超参与开关（`prime/config.py` DEFAULTS + train.py 参数）

| 符号 | 参数名 | 默认 | 作用 |
|---|---|---|---|
| $H$ | `--hidden` | 64 | 嵌入维 |
| — | `--epochs` | 30 | 训练轮数 |
| — | `--batch` | 32 | batch |
| $\lambda_{ppi}$ | `--lambda-ppi` | 0.2（可学习） | PPI 通道权重 |
| $\lambda_{go}$ | `--lambda-go` | 0.2（可学习） | GO 通道权重 |
| $w_{co}$ | 固定 | 0.2 | 共表达通道权重 |
| $\lambda_d$ | `--lambda-d` | 0.5（可学习） | 扰动空间 PPI 扩散权重 |
| $K$ | `--k-sparse` | 100 | α 门控 top-K |
| $\alpha$ | `--alpha` | 0.5 | 检索相似度中 STRING 权重（$1-\alpha$ 给 GO） |
| $k$ | `--k` | 20 | 图邻居检索邻居数 |
| $k'$ | `--knn-k` | 15 | 嵌入空间 kNN 邻居数 |
| $w$ | `--knn-w` | 0.85 | 嵌入 kNN 融合权重 |
| $\gamma_k$ | `--gate-k` | 1.0 | 门控饱和邻居数 |
| $\lambda_R$ | `--ridge-alpha` | 1.0 | Ridge 正则 |

---

## Algorithm 1　数据准备（`prime/data/dataset.py` + `splitter.py`）

```
输入: 参考 h5ad（含 obs.condition / obs.control / obs.split）、seed
输出: 扩展基因空间、条件张量、α 辅助张量、检索库

1.  读入 adata；X ← 稠密化 [n_cells, n_hvg]
2.  扩展基因空间: ext_names ← HVG 基因 ∪ {所有出现在扰动条件中的基因}
    （Norman 无扩展；Replogle 扩展 +675 个非 HVG 扰动基因）
3.  解析每个细胞的扰动基因索引: cond_genes[i] ← [ext 空间索引]
4.  训练/验证/测试条件 ← 读取 obs.split（由 simulation split 协议生成:
    75% 训练基因集 → 1-seen/2-seen/0-seen 分层；测试条件与训练条件无交集）
5.  参考量:
    μ_ctrl ← mean(X[split=train ∧ control])                      # [N_o]
    μ_pert ← mean over train 扰动条件质心                          # [N_o] (Systema O_pert)
6.  对每个有训练单基因条件的基因 g（∈ M）:
    Δ_g ← Σ_conditions (mean(X[cond]) − μ_ctrl) · n_cells / Σ n_cells   # 细胞数加权
    （同基因多条件如 'X+ctrl'、'ctrl+X' 合并）
7.  α 辅助: topk_idx[g] ← argsort(|Δ_g|)[−K:]（仅 g∈M；否则随机索引）
    has_single[g] ← (g ∈ M)
8.  张量: 每个扰动细胞配 1 个随机 ctrl 细胞（ctrl 条件细胞: x=y=自身）
    X_tr/Y_tr [n, N_o], G_tr [n, 2]（−1 填充）, M_tr [n, 2] bool
```

---

## Algorithm 2　[已剪除] 基因编码器（`PRIMEF._gene_embeddings`，三通道 + 可选掩码）

```
输入: mask_ids（可选，需屏蔽自身 token 的基因索引集）
输出: h ∈ R^{N×H}（跨样本共享，每 batch 只算一次）

1.  E ← GeneEmb(0..N−1)                                # [N,H]
2.  若 mask_ids ≠ ∅: E[mask_ids] ← mask_emb            # v22 掩码基因嵌入（可学习 [MASK] 向量）
3.  h ← ReLU(BN(E))
4.  # 通道①: 共表达 GNN
    pos ← SGConv_coexpr(EmbPos(0..N−1), E_coexpr, W_coexpr)    # 1 层, 无自环
    h ← h + w_co · pos
5.  # 通道②: PPI GNN（STRING ≥ 400, 边权 = score/1000）
    ppi_out ← SGConv_ppi(h, E_ppi, W_ppi)（1 层）
    h ← h + clamp(λ_ppi, ≥0) · ppi_out
6.  # 通道③: GO 二部图（基因 0..N−1 ⊕ GO term N..N+T−1; T=4000）
    x_all ← [h ; GO_TermEmb(0..T−1)]
    t ← ReLU(SGConv_go1(x_all, E_go)[N:])              # gene → term
    g ← SGConv_go2([h ; t], E_go)[:N]                  # term → gene
    h ← h + clamp(λ_go, ≥0) · g
7.  return MLP_trans(h)                                # [N,H]
```

## Algorithm 3　[已剪除] 扰动编码器（`PRIMEF._pert_embeddings`）

```
输入: h（Algorithm 2）
输出: d_all ∈ R^{N×H}（每个基因的"扰动嵌入"）

1.  d ← MLP_proj(h)                                    # 基因嵌入 → 扰动嵌入
2.  # 扰动空间 PPI 扩散（扰动信号沿物理互作边传播）
    for layer in PPI_diff_layers:                      # 默认 1 层
        out ← SGConv_diff(d, E_ppi, W_ppi)
        d ← d + clamp(λ_d, ≥0) · out                   # 残差形式（--diff-nores 可改为纯聚合）
3.  return d
```

## Algorithm 4　[已剪除] 前向（`PRIMEF.forward`）—— 融合 + α 门控 + FiLM 解码

```
输入: x [B,N_o]（ctrl 表达）, gids [B,2]（扰动基因索引, −1 填充）, mask [B,2], mask_ids（可选）
输出: x̂ [B,N_o]

1.  h ← Algorithm2(mask_ids);  d_all ← Algorithm3(h)
2.  # (可选 v23) 学习式检索头: 注意力聚合检索库
    若 retrieval:
        q ← W_q h;  k ← W_k h
        logits ← q kᵀ · scale / √H;  若 ret_prior: logits += 先验偏置(STRING+GO top-k)
        logits[~bank_valid] ← −∞
        Δ̂_head ← softmax(logits) @ delta_bank            # [N,N_o]
        Δ̂_head[bank_valid] ← delta_bank[bank_valid]        # 已测基因用实测值
    # (可选) 响应对齐头 / aux 头: δ̂_g = tanh(MLP(d_all|profile)) → resp_c [B,N_o]（可加合成）
3.  H ← h 扩展至 [B,N,H]
4.  # 组合融合（1/2 基因统一）
    d ← gather(d_all, gids) · mask                        # [B,2,H]
    d_sum ← Σ_slot d;  both ← mask₀∧mask₁
    d_prod ← (d₀⊙d₁)·both;  d_diff ← |d₀−d₁|·both
    c ← MLP_fuse([d_sum ; d_prod ; d_diff])               # [B,H] 组合条件嵌入
    H ← H + c[:,None,:]                                   # 广播到全部基因
5.  # 掩码 α 注意力（仅对 gid ∈ M 的扰动生效）
    act ← mask ∧ has_single[gids]                         # [B,2] 激活槽（1/2-seen）
    for (i,j) ∈ act:
        G_k ← topk[gids[i,j]]                             # [K] 该基因的响应基因
        h_k ← H[i, G_k]                                   # [K,H]
        feat ← [h_k ; d[i,j] ; h_k ⊙ d[i,j]]              # [K,3H]
        α ← σ(MLP_α(feat))                                # [K,1]
        H[i, G_k] += α · d[i,j]                           # index_add_ 累加
6.  # 解码（仅输出基因）
    H_o ← H[:, :N_o];  Hp ← ReLU(BN(H_o))                 # [B,N_o,H]
    f ← [Hp ; c ; Hp⊙c]                                   # FiLM 条件
    若 resp_head / retrieval: f ← [f ; resp_c 或 ΣΔ̂_head]  # 追加"响应空间"条件（逐基因标量）
    Δ ← MLP_film(f)                                       # [B,N_o]
7.  return x + Δ                                           # 残差预测扰动后表达
```

---

> **与附录 A 的关系**：Algorithm 5–8 描述的是 `experiments/response_transfer.py`（v31，**含**图邻居检索
> 与门控），仅作对照与消融记录。当前主模型 PRIME-F-P 是它的剪枝版：
> * Algorithm 5 的描述符在 PRIME-F-P 中**精简为 STRING node2vec 64 维**（去掉了 GO-SVD 32 + PPI 谱 32 + ctrl 统计 3）；
> * **Algorithm 6 的图邻居表在 PRIME-F-P 中已删除**（0-seen 净贡献 ≈ 0）；
> * Algorithm 7 的 Ridge 保留（目标同为去模板残差）；
> * Algorithm 8 的门控/图检索部分删除，只保留 kNN + 交互项 → 见 **Algorithm A5 / A7**。

## Algorithm 5　[对照：完整检索通路] 检索库与描述符（`experiments/response_transfer.py`）

```
输入: 训练集条件（split=train）
输出: bank ∈ R^{N×N_o}, M, 描述符矩阵 X_s ∈ R^{N×d}

1.  bank, M ← Algorithm 1 第 6 步（细胞数加权单基因响应）           # 仅训练集
2.  # 基因描述符（对全部基因均有定义）
    X_str ← STRING node2vec(64)          # ref-code/SLIM 提供的全基因嵌入, 缺失置零
    X_go  ← SVD_32(GO 成员矩阵)          # obo+gaf 自建, 中心化后 SVD
    X_spec← top-32 特征对(PPI 归一化邻接矩阵)   # eigsh(L_N) 谱坐标（含高频）
    X_ctrl← [mean, std, 检出率](训练 ctrl 细胞)  # 3 维
    X ← [X_str ; X_go ; X_spec ; X_ctrl];  X_s ← (X − μ)/σ          # 标准化
```

## Algorithm 6　[已删除] 图邻居表（STRING + GO-Jaccard）

```
1.  STRING 邻居: nbrs[g] ← {(v, score/1000)}（来自缓存的 PPI 图）
2.  GO 邻居: 对 GO 成员矩阵 M_go 计算 Jaccard 相似度
    sim(g,v) = |T_g ∩ T_v| / |T_g ∪ T_v|;  每基因保留 top-20 且 sim > 0.02
3.  合并: s(g,v) = α·(STRING 权重) + (1−α)·(GO Jaccard)              # α=0.5
    n_meas_nbr[g] = |{v ∈ 合并邻居(g) : v ∈ M}|
4.  retrieval(g) = Σ_{v ∈ top-k 已测邻居} s(g,v)·bank[v] / Σ s(g,v)   # k=20
```

## Algorithm 7　[对照：完整检索通路] Ridge 回退（闭式最小二乘）

```
1.  template ← μ_pert − μ_ctrl
2.  Y ← bank[M] − template                       # 去模板残差为目标
    W ← (X_s[M]ᵀ X_s[M] + λ_R I)⁻¹ X_s[M]ᵀ Y     # 闭式解（无梯度）
3.  ridge_pred ← X_s W + template                 # [N,N_o]
```

## Algorithm 8　[对照：完整检索通路] 逐基因预测（图门控 + kNN + 交互项）

```
输入: bank, M, 邻居表, ridge_pred, X_s
输出: Δ̂ ∈ R^{N×N_o}

for g in 0..N−1:
    if g ∈ M:  Δ̂[g] ← bank[g];  continue          # 已测基因: 直接用实测响应
    r ← retrieval(g)
    γ ← min(1, n_meas_nbr[g]/γ_k)                  # 有邻居 → 检索; 无 → Ridge
    base ← γ·r + (1−γ)·ridge_pred[g]  (若 r=None: base ← ridge_pred[g])
    # 嵌入空间 kNN（第二检索视图）
    sim ← cosine(X_s[M], X_s[g]);  top ← 取相似度 top-k'
    w ← max(sim[top],0)³
    knn ← Σ w·bank[M[top]] / Σ w
    Δ̂[g] ← (1−w_knn)·base + w_knn·knn              # w_knn = 0.85

# 组合合成（测试条件 c = {g₁,g₂}）
Δ̂_c ← Δ̂[g₁] + Δ̂[g₂]
若 interaction:
    # 交互项: 训练集实测组合残差在邻居对上的加权平均
    R[(i,j)] ← Δ_ij − bank[i] − bank[j]           # 训练集双基因条件, ∀i,j ∈ M
    Î ← Σ_{i∈N(g₁),j∈N(g₂)} w_i w_j R[(i,j)] / Σ w_i w_j
    Δ̂_c ← Δ̂_c + Î
x̂_c ← μ_ctrl + Δ̂_c                               # 输出（免训练, CPU 秒级）
```

---

## Algorithm 9　[已剪除] 三方融合（`experiments/final_fusion.py`）

```
输入: 三个预测器在测试条件上的预测 (v31 检索通路, v23 学习式检索, prime_f_ens 学习式集成)
输出: 融合预测 x̂_fusion

1.  # 权重选择: 留一 split 交叉验证
    for 每个权重组合 (w₁,w₂,w₃) ∈ 单纯形（步长 0.1）:
        for held ∈ {seed0, seed1, seed2}:
            目标(held) ← 0.5·corr_all_allpert(all) + 0.5·corr_all_allpert(0-seen)  ← 在其余两 seed 上
        取平均目标最大的组合
    最优: (0.7, 0.2, 0.1)
2.  Δ̂ ← w₁·Δ̂_v31 + w₂·Δ̂_v23 + w₃·Δ̂_ens（在预测空间加权）
3.  x̂_fusion ← Δ̂ + 相应参考（各预测器输出均为扰动后表达, 直接加权）
```

## Algorithm 10　[已剪除] 学习式通路训练（`prime/train.py`）

```
输入: 训练/验证张量、模型、超参
输出: best checkpoint（按验证集指标）

for epoch in 1..E:
    for batch in 打乱后的训练集（batch=32）:
        mask_ids ← ∅
        若 --mask-train:                       # v22 掩码基因训练
            gset ← 本 batch 出现的扰动基因
            mask_ids ← {g ∈ gset : g ∉ M} ∪ {g ∈ gset∩M : rand()<mask_p}
        x̂ ← Forward(batch.x, batch.gids, batch.mask, mask_ids)
        loss ← MSE(x̂, batch.y)
        若 aux_head: loss += w_aux·MSE(aux_pred[M], aux_target[M])
        若 resp_head: loss += w_resp·MSE(resp[M], resp_target[M])
        Adam 更新（lr=1e-3, StepLR(5, γ=0.5)）; 梯度裁剪 1.0
    验证: 对每个验证条件从 μ_ctrl 预测 → 逐条件 Pearson 均值（ctrl 参考）
    保存 best .pt（指标改善时）与 _last.pt（每 epoch, 含优化器状态, 支持 --resume）
```

## Algorithm 11　[仍在用] 评估协议（Systema, `/workspace/systema/src/run_systema_eval.py`）

```
输入: 预测 CSV（条件 × 基因）、参考 h5ad
1.  μ_ctrl ← mean(训练 ctrl 细胞);  μ_pert ← mean(训练扰动条件质心)
2.  对每个测试条件 c:
    Δ_true^ctrl ← mean(测试细胞) − μ_ctrl;  Δ_pred^ctrl ← x̂_c − μ_ctrl
    Δ_true^pert ← mean(测试细胞) − μ_pert;  Δ_pred^pert ← x̂_c − μ_pert
    top-20 DE ← uns['top_non_dropout_de_20'][c]（缺失时用 |Δ_true^ctrl| 排序）
    指标: corr_all = ρ(Δ_true^ctrl, Δ_pred^ctrl)
          corr_all_allpert = ρ(Δ_true^pert, Δ_pred^pert)        ← 主指标
          corr_20de_allpert, mse_20de, jaccard
3.  按 one_gene ∈ {1-gene, 2-gene} 与 n_train ∈ {0,1,2} 分层汇总（多 seed 取均值）
```

---

## 附：一个 batch 的数据流形状（Norman2019）

| 阶段 | 张量 | 形状 |
|---|---|---|
| 输入 | x / y | [32, 5045] |
| 扰动索引 | gids / mask | [32, 2] / [32, 2] |
| 基因嵌入 | h | [5045, 64]（每 batch 计算一次, 跨样本共享） |
| 扰动嵌入 | d_all | [5045, 64] |
| batch 扰动槽 | d | [32, 2, 64] |
| 组合融合 | c | [32, 64] |
| α 门控 | 激活槽数 A ≤ 64；h_k | [A, 100, 64] |
| 解码特征 | f | [32×5045, 3×64(+1)] |
| 输出 | x̂ | [32, 5045] |
| 检索库 | bank | [5045, 5045]（Replogle: [5675, 5000]） |

---
---

# 附录 A　PRIME-F-P（剪枝版：纯响应空间检索）伪代码

> **这是当前的主模型。** 依据 2026-09-11 审计（`PRUNE_REPORT.md`）：
> 学习式嵌入通路在 0-seen 上为负贡献（官方 3-seed 集成 −0.027）、在融合中权重仅 0.1，
> 去掉后整体 0.609→0.607 → **整条剪除**；图邻居检索通道净贡献 ≈ 0（去掉反而 +0.051）→ **删除**。
> 保留：响应库 + 嵌入 kNN + 描述符 Ridge + 组合交互项 + 幅度校准。
>
> 对应代码：`experiments/retrieval_model.py`（234 行，纯 numpy，**无训练、无 GPU、无 torch**）
> 记号：$N$ 扩展基因空间大小；$N_o$ 输出基因数（=HVG 数）；$\mathcal{M}$ 训练集已测单基因基因集合
> （Norman $|\mathcal{M}|{=}68$、Adamson 54、Replogle K562 733、RPE1 1,419、Tian 67–125）；
> $d$ 描述符维度（默认 64）；$k'$ 嵌入 kNN 邻居数（默认 15）；$w$ kNN 权重（默认 0.85）。

## A.0 超参（全部由训练集内部确定，**不使用测试集**）

| 符号 | 参数名 | 默认 | 作用 | 依据 |
|---|---|---|---|---|
| $k'$ | `--knn-k` | 15 | 嵌入空间邻居数 | 伪验证 8 vs 15 无差异 |
| $w$ | `--knn-w` | 0.85 | kNN 分量权重 | 伪验证 seed0 最优；⚠️ seed1 支持 0.0 → **最大超参风险** |
| $\lambda_R$ | `--lam` | 1.0 | Ridge 正则 | 未调（固定） |
| — | `--min-cells` | 5 | 入库条件最少细胞数 | 与官方一致 |
| — | `--calib` | 1 | 幅度校准开关 | §A.6 |
| — | `--no-ridge` / `--no-interaction` | 关 | 消融开关 | — |

## Algorithm A1　数据准备与检索库构建（`prime/data/dataset.py::PertDataset`）

```
输入: 参考 h5ad（obs.split 由 simulation split 协议生成）、seed
输出: 扩展基因空间、ctrl 均值 μ_ctrl、扰动质心 O_pert、响应库 B、库掩码 v

 1. 读 adata；X ← 稠密化 [n_cells, N_o]
 2. 扩展基因空间 ext_names ← HVG ∪ {所有扰动条件中出现的基因}
      （Norman 无扩展 N=N_o=5045；Replogle +675 → N=5675/N_o=5000）
 3. μ_ctrl ← mean(X[split=train ∧ control=1])                  # 只用训练集对照
 4. O_pert ← mean over 训练集各扰动条件质心                     # Systema 的 O_pert
 5. 模板向量 t ← O_pert − μ_ctrl                                # "扰动通用位移"
 6. 响应库:  for 每个训练集单基因条件 c = g+ctrl，细胞数 n_c ≥ 5:
        B[g] ← Σ_c n_c·(mean(X[c]) − μ_ctrl) / Σ_c n_c           # 细胞数加权平均
        v[g] ← True
    M ← {g : v[g] = True}                                        # 已测基因集合
 7. 返回 (N, N_o, μ_ctrl, O_pert, t, B, v, M)
```

**比喻**：$\mathcal{B}$ 是一本**老病历档案** —— 每个"已确诊病人"（已测基因）只有一条记录：
"敲掉他之后，全身 5045 项指标怎么变"。$t$ 是"**住院本身造成的通用反应**"（离开"诊断"本身的位移）。

## Algorithm A2　基因描述符（`RetrievalModel._descriptors`）

```
输入: ext_names, STRING node2vec 嵌入表 H5
输出: 标准化描述符 X_s [N, d]，单位向量 X_n [N, d]

 1. X ← 0[N, 64]
 2. for i, g in enumerate(ext_names):
        if g in h5: X[i] ← h5[g][:64]        # 缺失基因保持全 0
 3. X_s ← (X − mean_col) / (std_col + 1e-6)   # 逐维标准化
 4. X_n ← X_s / (‖X_s‖ + 1e-9)                # 用于余弦相似度
 5. 返回 X_s, X_n
```

**比喻**：这是每个基因的"**身份证 + 住址**"。STRING node2vec 把"蛋白互作图上的游走邻域"
压成 64 维向量 —— 功能/互作相近的基因，住址就相近（余弦相似度高）。
★ 缺失嵌入的基因（Norman 命中 2583/5045、RPE1 命中 5535/5675）会被第 3 步放大噪声，
但第 4 步对零向量无效 → 见 A5 的兜底分支。

## Algorithm A3　描述符 → 响应 Ridge 回退（闭式最小二乘）

```
输入: X_s, B, v, t, λ_R
输出: 全体基因的 Ridge 预测 R [N, N_o]

 1. X_m ← X_s[M]                                  # 只用已测基因拟合
 2. Y_m ← B[M] − t                                # 目标 = 去模板残差（模板由 μ_ctrl 可推，不占容量）
 3. W   ← solve(X_mᵀ X_m + λ_R I, X_mᵀ Y_m)       # 闭式解 [d, N_o]，无梯度迭代
 4. R   ← X_s W + t                               # 全体基因（含未测）预测
 5. 返回 R
```

**比喻**：**"以貌取人"的换算表**。对没有任何已测邻居的"新人"，只能靠身份证上的信息
（功能住址）用一张线性换算表猜他的反应。先减掉 $t$ 是先把"住院通用反应"扣掉，
让换算表专心学"个人特异反应"。

## Algorithm A4　组合交互项库（`RetrievalModel._combo_residuals`）

```
输入: 训练集条件、B, v, μ_ctrl
输出: 残差字典 R_int: (i,j) → 向量，i<j

 1. for 每个训练集双基因条件 c = g_i+g_j（细胞数 ≥ 5）:
 2.     if not (v[i] and v[j]): continue          # 两基因都已测才可用
 3.     Δ_ij  ← mean(X[c]) − μ_ctrl
 4.     R_int[(i,j)] ← Δ_ij − B[i] − B[j]         # 非加性残差（协同/拮抗）
 5. 返回 R_int        # Norman seed0 实测 37 条（两基因都已测的训练组合）
```

**比喻**：**"1+1 ≠ 2"的修正表**。药 A 降血压 10、药 B 降 10，一起吃却降 25 ——
多出来的 5 就是交互项。这张表记录了所有"**已经一起试过的药对**"多出来的那部分。

## Algorithm A5　未见基因的响应检索（`RetrievalModel._predict_gene`）★ 核心

```
输入: 基因索引 g, B, v, M, X_n, R, k', w
输出: Δ̂_g [N_o]

 1. if g ∈ M: return B[g]                         # 已测基因：直接查档，不猜
 2. base ← R[g]                                   # 兜底：Ridge 换算（--no-ridge 时置 0）
 3. if w > 0:
 4.     if ‖X_n[g]‖ < 1e-9: return base           # 无嵌入 → 只能靠 Ridge
 5.     sim ← X_n[M] · X_n[g]                     # 与每个已测基因的余弦相似度 [|M|]
 6.     idx ← top-k'(sim)                         # k'=15 个"住址最近"的已测基因
 7.     ω   ← max(sim[idx], 0)^3                  # 立方加权：越像，权重涨得越快
 8.     if Σω < 1e-9: return base
 9.     knn ← Σ_j ω_j · B[M_j] / Σω               # ★ 借用邻居的实测响应（不是相似度本身）
10.     return (1−w)·base + w·knn                 # 主分量是 kNN
11. return base
```

**比喻**：**"查不到就找最像的病友借病历"**。
第 9 步是全项目的关键设计与文献依据所在：**迁移的是"实测响应"$\mathcal{B}$，而不是相似度本身**
（审计已证明在图/相似度空间传播是低通滤波，只解释 10–12% 方差）。
第 10 步 `w=0.85` 意味着最终预测 **85% 来自病友的实测病历、15% 来自换算表**。

## Algorithm A6　幅度校准（`RetrievalModel._predict_all`）— 本轮新增

```
输入: {Δ̂_g}, μ_ctrl, O_pert, M
输出: 校准后的 {Δ̂_g}

 1. 目标幅度  T ← ‖O_pert − μ_ctrl‖              # 训练集"对照→扰动"整体位移
 2. 当前幅度  C ← mean_{g ∉ M} ‖Δ̂_g‖
 3. s ← T / max(C, 1e-12)
 4. for 所有 g:  Δ̂_g ← s · Δ̂_g
```

**为什么必须做**：$\hat\Delta_g$ 是一堆实测响应的**凸组合** → 幅度被"平均化"而偏小
（Tian 上预测/真值幅度 = 0.605）。Pearson 对尺度不敏感，但**质心判别基于欧氏距离，对尺度极敏感**：
幅度偏小 → 预测落点离所有 GT 质心都远 → 判别全错。
实测系数：Norman 0.70 / Adamson 0.82–0.90 / Replogle K562 0.82 / RPE1 1.03–1.11。

⚠️ **反例（已废弃）**：目标改用"库内单基因 Δ 的平均幅度"时，库大时会过度放大
（Replogle：库 ‖Δ‖≈6 而测试位移≈3 → 系数 1.98 → `corr_all_allpert` 0.445→0.378，全面变差）。

**比喻**：**"药效强度还原"**。你把 15 个病友的病历平均，反应当然被磨平了 ——
需要按"住院整体位移"这个标尺把强度拉回真实水平，否则"方向对但力度不够"会被质心判别判为全错。

## Algorithm A7　条件预测（`RetrievalModel.predict_condition`）— 加性合成

```
输入: 扰动基因索引列表 P（|P| ∈ {1,2}）
输出: 预测表达 x̂ [N_o]

 1. Δ̂ ← Σ_{g ∈ P} Δ̂_g                          # 加性合成（单基因/组合统一）
 2. if |P| = 2 and (min P, max P) ∈ R_int:
 3.     Δ̂ ← Δ̂ + R_int[(min P, max P)]           # 若"这对药"本身在训练集中试过，直接加修正
 4. x̂ ← μ_ctrl + Δ̂
 5. 返回 x̂
```

**比喻**：**"配方叠加 + 已知配伍修正"**。先把每个成分的效应加起来；
如果这**两个成分恰好一起被试过**，就直接查配伍表补上协同/拮抗项。

## A8　推理复杂度

| 阶段 | 复杂度 | 说明 |
|---|---|---|
| 响应库 B | $O(\|\text{训练单基因条件}\| \cdot N_o)$ | 一次性，秒级 |
| 描述符 X | $O(N d)$ | 读 H5 表，秒级 |
| Ridge W | $O(\|M\| d^2 + d^2 N_o)$ | 闭式 `solve`；$W$ 参数量 $d \times N_o = 64 \times 5045 = 322{,}880$（v31 对照版描述符 131 维 → 660,895） |
| 逐基因检索 | $O(\|M\| d)$ 每基因 | 全基因 $O(N\|M\| d)$；可用矩阵乘一次性算完 |
| **训练** | **$O(1)$（无）** | **无梯度迭代、无 GPU、无 checkpoint** |

| 对比项 | PRIME-F (v33) | **PRIME-F-P** |
|---|---|---|
| 神经网络参数 | 1,010,501 × 9 成员 | **0** |
| 训练成本 | 30 epoch × 9 run ≈ 9 GPU·小时 | **0** |
| 依赖 | torch + torch_geometric + PPI/GO 图 + gobip 缓存 1.5 GB | **numpy + STRING 嵌入表** |
| 推理 | GPU，分钟级 | **CPU，秒级** |
| 官方 2-gene all / 0-seen | 0.6093 / 0.3484 | 0.6055（校准后）/ 0.3414 |

## 附：PRIME-F-P 数据流形状（Norman2019）

| 量 | 形状 | 说明 |
|---|---|---|
| X | [89357, 5045] | 稠密表达 |
| B（响应库） | [5045, 5045] | 仅 68 行非零（$\mathcal{M}$） |
| X_s / X_n | [5045, 64] | STRING node2vec 描述符 |
| W | [64, 5045] | Ridge 闭式解（322,880 个数，唯一的"参数"） |
| R（Ridge 预测） | [5045, 5045] | 全体基因 |
| sim | [68] | 与已测基因的余弦相似度 |
| Δ̂_g | [5045] → 500 行非零即够 | 每基因响应 |
| x̂（单条件） | [5045] | 输出，写 CSV |

---
---

# 附录 B　结构演化与最终架构（PRIME-F-M）

> 记录从 v33 到最终 3 模块模型的**逐组件删除依据**，全部为实测（3 seed 官方 Systema 协议）。
> 对应代码：`experiments/pruned_model.py`（172 行，核心检索逻辑 29 行）。

## B.1 演化路径

| 阶段 | 组成 | Norman 2-gene all | Adamson | Replogle K562 | 参数量/训练 |
|---|---|---|---|---|---|
| **v33**（学习式 + 检索融合） | 7 模块 + 1.01M 参数神经通路 ×9 成员 | 0.6093 | — | — | 9.1M 参数、9 GPU·h |
| **v31**（检索通路，含图邻居） | 响应库 + 图邻居检索 + Ridge + kNN + 交互项 + 门控 | 0.5987 | 0.3985 | 0.4402 | 0、无训练 |
| **PRIME-F-P**（首轮剪枝） | 响应库 + kNN + Ridge + 交互项 + 校准 | 0.5983 | 0.3933 | 0.4545 | 0、无训练 |
| **PRIME-F-M**（最终，本附录） | **响应库 + 嵌入 kNN + 幅度校准** | **0.6024** | **0.4419** | 0.4521 | **0、无训练** |

## B.2 逐组件删除依据（消融实测）

| 被删组件 | 判据 | 数字 |
|---|---|---|
| 学习式嵌入通路（GNN 三通道 + α + FiLM） | 0-seen 负贡献；融合权重仅 0.1 | 0-seen = −0.027；去掉后 0.609→0.607 |
| 图邻居检索（STRING+GO + 门控） | 0-seen 净贡献 ≈ 0 | α=0.5 vs 0.0：0.304 vs 0.300；去掉反而 +0.051 |
| **Ridge 描述符回退** | **完全未生效** | 含 Ridge 与不含 Ridge 的预测逐元素相差 ≤ 1.5%；且去掉后在 Norman/Adamson 上**更好** |
| **组合交互项** | **命中 0 条测试条件** | 测试组合与训练组合按 split 定义不相交；`--no-interaction` 与默认输出 **max\|Δ\| = 0.000000** |
| 幅度校准 | **不可删** | 去掉后质心判别崩塌（Tian 上预测/真值幅度 0.605 → 判别全错）；Replogle 0.4545→0.4449 |

## B.3 最终架构（3 模块）

```
输入: 未见基因 g（可能 1 或 2 个）
┌──────────────────────────────────────────────────────────────┐
│ ① 响应库 B        B[g] = 训练集单基因条件实测 Δ（细胞数加权）  │
│                   已知基因 → 直接查库，不猜                     │
├──────────────────────────────────────────────────────────────┤
│ ② 嵌入 kNN        sim = cos(X_n[M], X_n[g])                  │
│                   idx = top-k′ 已测基因；ω = max(sim,0)³      │
│                   Δ̂_g = Σ ω·B[idx] / Σω                      │
│                   兜底：无嵌入/无正相似邻居 → 全局平均 Δ        │
├──────────────────────────────────────────────────────────────┤
│ ③ 幅度校准        s = ‖O_pert − μ_ctrl‖ / mean‖Δ̂_unseen‖      │
│                   Δ̂ ← s·Δ̂                                    │
└──────────────────────────────────────────────────────────────┘
输出: x̂ = μ_ctrl + Σ_g Δ̂_g
```

## Algorithm B1　PRIME-F-M 完整伪代码（`experiments/pruned_model.py`）

```
输入: 参考 h5ad（含 obs.split / obs.control）、STRING node2vec 嵌入表、k′=15
输出: 每个测试条件的预测表达 x̂

# ── 准备（全部只用训练集）─────────────────────────────────
1.  μ_ctrl ← mean(X[train ∧ control])                       # 对照均值
2.  O_pert ← mean over 训练集各扰动条件质心                  # 扰动质心均值
3.  for 每个训练集单基因条件 c = g+ctrl（细胞数 ≥ 5）:
4.      B[g] ← Σ_c n_c·(mean(X[c]) − μ_ctrl) / Σ_c n_c       # ① 响应库
5.  M ← {g : B[g] 有定义}
6.  X ← STRING node2vec 64 维；缺失基因置 0
7.  X_s ← (X − mean) / (std + 1e-6)；X_n ← X_s / (‖X_s‖ + 1e-9)
8.  g_mean ← mean_{g∈M} B[g]                                 # 兜底向量

# ── 逐基因检索 ────────────────────────────────────────────
9.  for g in 0..N−1:
10.     if g ∈ M:            Δ̂_g ← B[g];  continue          # 已知 → 查库
11.     if ‖X_n[g]‖ < 1e-9:  Δ̂_g ← g_mean; continue         # 无嵌入 → 兜底
12.     sim ← X_n[M] · X_n[g]
13.     idx ← argsort(−sim)[:k′]
14.     ω   ← max(sim[idx], 0)³
15.     Δ̂_g ← (Σ_j ω_j·B[M_j]) / Σω        if Σω > 1e-9      # ② 检索
16.          else g_mean                                      # 兜底

# ── ③ 幅度校准 ────────────────────────────────────────────
17. T ← ‖O_pert − μ_ctrl‖
18. C ← mean_{g∉M} ‖Δ̂_g‖
19. Δ̂ ← (T / max(C, 1e-12)) · Δ̂

# ── 条件预测 ──────────────────────────────────────────────
20. x̂ ← μ_ctrl + Σ_{g ∈ P} Δ̂_g        # P = 该条件的扰动基因集合（1 或 2 个）
21. return x̂
```

**复杂度**：步骤 3–5 一次 $O(|\text{单基因条件}| \cdot N_o)$；
步骤 9–16 每基因 $O(|M| d)$，全基因可写成一次 $O(N|M| d)$ 矩阵乘；
**无参数、无训练、无 GPU**。

## B.4 各模块的形象比喻

| 模块 | 比喻 | 一句话 |
|---|---|---|
| 响应库 $\mathcal{B}$ | **老病历档案** | 每个已测基因只有一条记录：敲掉它之后全身指标怎么变 |
| 嵌入空间 $X$ | **基因的身份证 + 住址** | STRING 互作图上"邻居是谁"压成 64 维坐标，住址近 = 干同一行的 |
| 嵌入 kNN | **找最像的病友借病历** | 迁移的是**实测响应**本身，不是相似度 |
| 幅度校准 $s$ | **药效强度还原** | 15 份病历一平均，反应被磨平，要按标尺拉回真实力度 |
| 加性合成 | **配方叠加** | 两个基因一起扰动 = 各自 Δ 相加 |
| ~~Ridge 回退~~ | ~~以貌取人的换算表~~ | 实测从未启用，已删 |
| ~~交互项~~ | ~~1+1≠2 配伍表~~ | 命中 0 条测试条件，已删 |
| ~~图邻居检索~~ | ~~按关系名册找病友~~ | 净贡献 ≈ 0，已删 |
| ~~学习式通路~~ | ~~三张地图叠加导航~~ | 0-seen 负贡献，已删 |

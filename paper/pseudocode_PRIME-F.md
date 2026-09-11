# PRIME-F 伪代码（严格对照实际代码）

> 对应代码：`prime/model/prime_f.py`（学习式通路）、`experiments/response_transfer.py`（检索通路）、
> `experiments/final_fusion.py`（融合）、`prime/train.py`（训练/评估入口）、`prime/data/dataset.py`（数据管线）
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

## Algorithm 2　基因编码器（`PRIMEF._gene_embeddings`，三通道 + 可选掩码）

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

## Algorithm 3　扰动编码器（`PRIMEF._pert_embeddings`）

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

## Algorithm 4　前向（`PRIMEF.forward`）—— 融合 + α 门控 + FiLM 解码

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

## Algorithm 5　检索库与描述符（`experiments/response_transfer.py`）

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

## Algorithm 6　图邻居表（STRING + GO-Jaccard）

```
1.  STRING 邻居: nbrs[g] ← {(v, score/1000)}（来自缓存的 PPI 图）
2.  GO 邻居: 对 GO 成员矩阵 M_go 计算 Jaccard 相似度
    sim(g,v) = |T_g ∩ T_v| / |T_g ∪ T_v|;  每基因保留 top-20 且 sim > 0.02
3.  合并: s(g,v) = α·(STRING 权重) + (1−α)·(GO Jaccard)              # α=0.5
    n_meas_nbr[g] = |{v ∈ 合并邻居(g) : v ∈ M}|
4.  retrieval(g) = Σ_{v ∈ top-k 已测邻居} s(g,v)·bank[v] / Σ s(g,v)   # k=20
```

## Algorithm 7　Ridge 回退（闭式最小二乘）

```
1.  template ← μ_pert − μ_ctrl
2.  Y ← bank[M] − template                       # 去模板残差为目标
    W ← (X_s[M]ᵀ X_s[M] + λ_R I)⁻¹ X_s[M]ᵀ Y     # 闭式解（无梯度）
3.  ridge_pred ← X_s W + template                 # [N,N_o]
```

## Algorithm 8　检索通路逐基因预测（门控 + kNN + 交互项）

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

## Algorithm 9　三方融合（`experiments/final_fusion.py`）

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

## Algorithm 10　学习式通路训练（`prime/train.py`）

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

## Algorithm 11　评估协议（Systema, `/workspace/systema/src/run_systema_eval.py`）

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

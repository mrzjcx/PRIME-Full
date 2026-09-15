"""PRIME-F1：知识条件化 + 掩码 α 注意力 + 低秩特异头 + 交互头。

设计公理（由 analysis/step0* 的实测证据冻结，每条都可在消融中关掉）：
  A1 嵌套性     : 已测基因直接用响应库（等价 additive/CARE），学习部分只负责未见基因与交互
  A2 结构性防作弊: 学习输出走训练集效应低秩基 B（置换 null 实测 r≈8），参数量 ~8×10⁴
  A3 一模块一机制: 每个模块对应一个已实测机制，均可单独关闭做消融
  A4 固定先验    : 关系融合用"知识可用度门控"（由度决定），不用自由可学习 λ

推理公式（当前定版配置 --coef-src f --no-mask --augment-feats）:
  F[386] = [ node2vec 64 ‖ 共表达主坐标 64 ‖ A_ppi·F 128 ‖ A_go·F 128 ‖ log度 2 ]
  Δ̂(g)   = α(g,P) ⊙ ( resp_mean + coef_lin(F_g) @ B )        # M1/M3/M4
  Δ̂(g1,g2) = Δ̂(g1) + Δ̂(g2) + int_mlp([h1,h2,h1⊙h2,scal]) @ B  # M5
  条件预测 = Σ_{g} [ bank[g]（已测） | Δ̂(g)（未测） ] + 组合交互项

模块（参数量 79,062）:
  M1 知识编码器   : enc 386→64→64；PPI/GO 两类边各自 mean-aggregate → 按可用度门控残差融合
  M2 扰动编码器   : d = AttnPool({h_t : t ∈ T(P)})，T(P) 为靶集合（药物线接口，无需新模块）
  M3 掩码 α 注意力: α(g,P)=exp(clamp(⟨u_g,v_P⟩+a_g+b_P,±2))，以 1 为中心；掩码只作用于偏离量
  M4 低秩特异头   : B = 训练集效应 SVD 前 16 维；coef_src='f' 时为线性头（与闭式 ridge 同构）
  M5 交互头       : [h1,h2,h1⊙h2, cos(δ1,δ2),‖δ1+δ2‖,‖δ1‖,‖δ2‖] → 低秩交互系数
  M6 药物接口     : 扰动输入统一为 List[target_id]（基因扰动 = 单元素）
"""
import torch
import torch.nn as nn


def _mlp(dims, act=nn.ReLU, last_act=None, dropout=0.0):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        last = i == len(dims) - 2
        if not last:
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        elif last_act is not None:
            layers.append(last_act())
    return nn.Sequential(*layers)


class PRIME_F1(nn.Module):
    def __init__(self, n_genes, n_out, n_feat, rank=16, hidden=64, dropout=0.0,
                 use_graph=True, use_alpha=True, use_inter=True, use_mask=True,
                 linear_enc=False, coef_src='f', alpha_mode='exp_mask'):
        super().__init__()
        self.n_genes, self.n_out, self.rank = n_genes, n_out, rank
        self.use_graph, self.use_alpha = use_graph, use_alpha
        self.use_inter, self.use_mask = use_inter, use_mask

        enc_dims = [n_feat, hidden] if linear_enc else [n_feat, hidden, hidden]
        self.enc = _mlp(enc_dims, dropout=dropout)
        # 注意：不使用逐基因自由 embedding（n_genes×hidden = 323k 参数）——
        # 它只能记住训练基因、对未见基因无贡献，且会淹没仅 ~70 条训练样本的编码器。

        # M1：两类关系各自投影 + 可用度门控（gate 输入 = log1p(度)）
        self.rel_proj = nn.ModuleList([_mlp([hidden, hidden], dropout=dropout)
                                       for _ in range(2)])
        self.rel_gate = nn.ModuleList([nn.Linear(1, 1) for _ in range(2)])

        # M2：扰动编码（靶集合池化）
        self.pert_proj = _mlp([hidden, hidden], dropout=dropout)

        # M3：掩码 α —— 双线性注意力 α(g,P)=σ(⟨u_g,v_P⟩+a_g+b_P)
        # 用双线性形式而非 [h;d;h⊙d] 拼接：等价表达力、显存 O(N·B) 而非 O(N·B·H)
        self.attn_k = 32
        self.alpha_u = _mlp([hidden, hidden, self.attn_k], dropout=dropout)
        self.alpha_v = _mlp([hidden, hidden, self.attn_k], dropout=dropout)
        self.alpha_bg = nn.Linear(hidden, 1)
        self.alpha_bp = nn.Linear(hidden, 1)
        # 两种门控：
        #   sigmoid  : α∈(0,1)，只能衰减（实测有害：值域受限）
        #   exp_mask : α=exp(logit) 以 1 为中心，且**掩码只作用于偏离量**
        #              α = 1 + mask·(exp(logit)−1) → 初始严格为 1，模型嵌套于线性主干
        self.alpha_mode = alpha_mode
        for lin in (self.alpha_bg, self.alpha_bp):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

        # M4：低秩响应系数。coef_src='f' 时用**线性**头直接吃原始特征（与闭式 ridge 同构，
        # 保证嵌套：α≡const 时模型等价于 ridge）；coef_src='h' 时用图平滑后的表示。
        self.coef_src = coef_src
        self.coef_lin = nn.Linear(n_feat, rank)
        self.coef_mlp = _mlp([hidden, hidden, rank], dropout=dropout)

        # M5：交互头
        self.int_mlp = _mlp([3 * hidden + 4, hidden, rank], dropout=dropout)

        # 低秩基 B（由训练集效应 SVD 给出，作为 buffer，不参与梯度）
        self.register_buffer('B', torch.zeros(rank, n_out))
        self.register_buffer('resp_mean', torch.zeros(n_out))   # 训练集平均响应（低秩重构的偏移项）
        self.register_buffer('logdeg', torch.zeros(n_genes, 2))
        self.register_buffer('mask_all', torch.ones(n_genes))
        self.register_buffer('scalars', torch.zeros(n_genes, 4))
        self._cache = None

    # ── 知识编码（与条件无关 → 每次前向只算一次）──
    def coef_from(self, F, h, gidx):
        if self.coef_src == 'f':
            return self.coef_lin(F[gidx])
        if self.coef_src == 'h':
            return self.coef_mlp(h[gidx])
        # both = 原始特征线性路 + 图平滑非线性路（互补：前者是高方差低偏置的核，
        #        后者带知识图平滑的先验）
        return self.coef_lin(F[gidx]) + self.coef_mlp(h[gidx])

    def encode(self, F, graphs=None, mask_mat=None):
        if self._cache is not None:
            return self._cache
        h = self.enc(F)
        if self.use_graph and graphs is not None:
            for r, rel in enumerate(('ppi', 'go_similar')):
                ei, ew = graphs[rel]
                if ei.numel() == 0:
                    continue
                msg = h[ei[0]] * ew[:, None]
                agg = torch.zeros_like(h).index_add_(0, ei[1], msg)
                deg = torch.zeros(h.shape[0], device=h.device).index_add_(0, ei[1], ew)
                hr = agg / deg.clamp(min=1e-6)[:, None]
                g = torch.sigmoid(self.rel_gate[r](self.logdeg[:, r:r + 1]))
                h = h + g * self.rel_proj[r](hr)
        self._cache = h
        return h

    def clear_cache(self):
        self._cache = None

    # ── 基因级响应（向量化，用于"知识→响应"任务）──
    def gene_response(self, h, gidx, masks=None, F=None):
        """gidx: [B] 基因索引；masks: [B, n_genes] 可选掩码。返回 [B, n_out]"""
        d = self.pert_proj(h[gidx])                                  # M2（单基因：T(P)={g}）
        c = self.coef_from(F, h, gidx)
        R = self.resp_mean + c @ self.B                               # M4 [B, n_out]
        if not self.use_alpha:
            return R
        a = self.alpha_map(h, d, masks)                              # [B, n_genes]
        if self.alpha_mode == 'sigmoid' and self.use_mask and masks is not None:
            a = a * masks
        return a * R

    def interaction_batch(self, h, i, j, scal):
        """i,j: [B] 基因索引；scal: [B,4]。返回 [B, n_out]"""
        hi, hj = h[i], h[j]
        return self.int_mlp(torch.cat([hi, hj, hi * hj, scal], dim=1)) @ self.B

    # ── 单条件预测 ──
    def alpha_map(self, h, d, masks=None):
        """d: [B,H] → α [B, n_genes]（双线性注意力 + 逐基因/逐扰动偏置）"""
        U = self.alpha_u(h)                                   # [N,k]
        V = self.alpha_v(d)                                   # [B,k]
        logit = (U @ V.t() + self.alpha_bg(h) + self.alpha_bp(d).t()).t()   # [B,N]
        if self.alpha_mode == 'sigmoid':
            a = torch.sigmoid(logit)
        else:
            a = torch.exp(torch.clamp(logit, -2.0, 2.0))
            if self.use_mask and masks is not None:
                a = 1.0 + masks * (a - 1.0)      # 掩码只作用于"偏离 1"的部分
        return a

    def condition_delta(self, h, tgt_idx, mask_vec=None, use_alpha=True, F=None):
        """tgt_idx: 靶集合索引（基因扰动=1 个；药物=多个靶点）。返回 Δ_spec [n_out]"""
        d = self.pert_proj(h[tgt_idx].mean(0))                      # M2
        c = self.coef_from(F if F is not None else h, h, tgt_idx)
        R = self.resp_mean + c @ self.B                              # M4 [n_out]
        if self.use_alpha and use_alpha:
            a = self.alpha_map(h, d[None], None if mask_vec is None else mask_vec[None])[0]
            if self.alpha_mode == 'sigmoid' and self.use_mask and mask_vec is not None:
                a = a * mask_vec
            return a * R
        return R

    def interaction(self, h, i, j, scal):
        """M5 交互头：返回 Δ_int [n_out]"""
        hi, hj = h[i], h[j]
        x = torch.cat([hi, hj, hi * hj, scal])
        return self.int_mlp(x) @ self.B

    # ── 前向（训练用）：cc = 条件列表 [(genes, scalars, mask), ...] ──
    def forward(self, F, cc, graphs=None):
        h = self.encode(F, graphs)
        outs = []
        for genes, scal, mask_vec in cc:
            dh = self.condition_delta(h, genes, mask_vec)
            if len(genes) == 2 and self.use_inter:
                dh = dh + self.interaction(h, genes[0], genes[1], scal)
            outs.append(dh)
        return torch.stack(outs)

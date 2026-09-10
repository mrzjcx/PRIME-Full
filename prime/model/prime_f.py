"""PRIME-F 模型（独立实现，不依赖 GEARS 代码）。

结构:
  基因编码器   E_g + 0.2·GNN_coexpr(E) + λ_ppi·GNN_ppi(·) + λ_go·GNN_go(·) → h_g
  扰动编码器   d_g = proj(h_g)                     （PPI/GO/共表达条件化的基因嵌入投影）
  组合融合     c = Fuse([Σd; d1⊙d2; |d1−d2|])       显式建模非加性
  掩码 α 注意力  top-K 响应基因上的基因-扰动门控（仅对训练有单基因数据的扰动生效）
  解码器       Δx̂ = FiLM([h_g; c; h_g⊙c]);  x̂ = x + Δx̂   （残差）
  损失         MSE(x̂, y)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SGConv, GATConv


class MLP(nn.Module):
    def __init__(self, sizes, batch_norm=True, last_layer_act='linear'):
        super().__init__()
        layers = []
        n = len(sizes) - 1
        for s in range(n):
            layers.append(nn.Linear(sizes[s], sizes[s + 1]))
            if s < n - 1:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(sizes[s + 1]))
                layers.append(nn.ReLU())
            elif last_layer_act == 'ReLU':
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class PRIMEF(nn.Module):
    def __init__(self, num_genes, hidden,
                 coexpr_ei, coexpr_ew,
                 ppi_ei, ppi_ew,
                 go_ei=None, n_go_terms=0,
                 topk=None, has_single_gene_data=None,
                 k_sparse=100,
                 num_output=None,
                 lambda_ppi=0.2, lambda_go=0.2,
                 lambda_ppi_learnable=True, lambda_go_learnable=True,
                 lambda_d=0.5, lambda_d_learnable=True,
                 lambda_go_d=0.5, lambda_go_d_learnable=True,
                 coexpr_weight=0.2, num_ppi_layers=1, num_go_layers=2,
                 num_pert_ppi_layers=1, use_pert_ppi=True, use_pert_go=False,
                 attn_diff=False, per_gene_decode=False,
                 aux_response=False, aux_weight=0.1,
                 diff_ei=None, diff_ew=None,
                 resp_head=False, resp_aux_weight=0.02,
                 resp_profile=False, prior_profile=None, prior_dim=0,
                 diff_nores=False,
                 mask_train=False, mask_unmeasured=False, mask_p=0.3,
                 retrieval=False, ret_prior_w=0.0, ret_prior_k=0):
        super().__init__()
        self.num_genes = num_genes
        self.num_output = num_output if num_output is not None else num_genes
        self.hidden = hidden
        self.coexpr_weight = coexpr_weight
        self.k_sparse = k_sparse
        self.use_ppi = ppi_ei is not None
        self.use_go = go_ei is not None
        self.use_pert_ppi = use_pert_ppi and self.use_ppi
        self.use_pert_go = use_pert_go and self.use_go
        self.resp_head_on = resp_head
        self.resp_aux_weight = resp_aux_weight
        self.resp_profile = resp_profile
        self.diff_nores = diff_nores
        self.mask_train = mask_train          # 训练时屏蔽扰动基因自身嵌入
        self.mask_unmeasured = mask_unmeasured  # 推理时屏蔽"无单基因测量"基因的嵌入
        self.retrieval = retrieval            # 检索式响应迁移
        if resp_profile:
            self.register_buffer('prior_profile',
                                 torch.as_tensor(prior_profile, dtype=torch.float32))
            self.prior_dim = prior_dim
        # 扰动空间扩散图（默认全 PPI 图；可替换为 top-k 稀疏图）
        if diff_ei is not None:
            self.register_buffer('diff_ei', diff_ei)
            self.register_buffer('diff_ew', diff_ew)
        else:
            self.diff_ei = self.diff_ew = None

        # 图
        if coexpr_ei is not None:
            self.register_buffer('coexpr_ei', coexpr_ei)
            self.register_buffer('coexpr_ew', coexpr_ew)
        else:
            self.coexpr_ei = self.coexpr_ew = None
        if self.use_ppi:
            self.register_buffer('ppi_ei', ppi_ei)
            self.register_buffer('ppi_ew', ppi_ew)
        if self.use_go:
            self.register_buffer('go_ei', go_ei)
            self.n_go_terms = n_go_terms
            self.go_term_emb = nn.Embedding(n_go_terms, hidden, max_norm=True)

        # λ 融合权重（可学习，截断到 [0, ∞)）
        if lambda_ppi_learnable:
            self.lambda_ppi = nn.Parameter(torch.tensor(float(lambda_ppi)))
        else:
            self.register_buffer('lambda_ppi', torch.tensor(float(lambda_ppi)))
        if self.use_go and lambda_go_learnable:
            self.lambda_go = nn.Parameter(torch.tensor(float(lambda_go)))
        elif self.use_go:
            self.register_buffer('lambda_go', torch.tensor(float(lambda_go)))

        # 基因编码器
        self.gene_emb = nn.Embedding(num_genes, hidden, max_norm=True)
        self.emb_pos = nn.Embedding(num_genes, hidden, max_norm=True)
        self.coexpr_layer = SGConv(hidden, hidden, 1, add_self_loops=False)
        self.ppi_layers = nn.ModuleList(
            [SGConv(hidden, hidden, 1, add_self_loops=False)
             for _ in range(num_ppi_layers)])
        self.go_layer1 = SGConv(hidden, hidden, 1, add_self_loops=False)
        self.go_layer2 = SGConv(hidden, hidden, 1, add_self_loops=False)

        # 变换与融合
        self.bn_emb = nn.BatchNorm1d(hidden)
        self.bn_pert = nn.BatchNorm1d(hidden)
        self.emb_trans_v2 = MLP([hidden, hidden, hidden], last_layer_act='ReLU')
        # 扰动编码器: d_g = proj(h_g) + λ_d · PPI 扩散（扰动信号沿蛋白互作边传播）
        self.pert_proj = MLP([hidden, hidden, hidden], last_layer_act='ReLU')
        self.attn_diff = attn_diff
        if attn_diff:
            self.pert_ppi_layers = nn.ModuleList(
                [GATConv(hidden, hidden, heads=1, concat=False, edge_dim=1,
                         add_self_loops=False)
                 for _ in range(num_pert_ppi_layers)])
            self.pert_ppi_ew = ppi_ew.unsqueeze(-1)
        else:
            self.pert_ppi_layers = nn.ModuleList(
                [SGConv(hidden, hidden, 1, add_self_loops=False)
                 for _ in range(num_pert_ppi_layers)])
        if lambda_d_learnable:
            self.lambda_d = nn.Parameter(torch.tensor(float(lambda_d)))
        else:
            self.register_buffer('lambda_d', torch.tensor(float(lambda_d)))
        if self.use_pert_go and lambda_go_d_learnable:
            self.lambda_go_d = nn.Parameter(torch.tensor(float(lambda_go_d)))
        elif self.use_pert_go:
            self.register_buffer('lambda_go_d', torch.tensor(float(lambda_go_d)))
        self.pert_go_layer1 = SGConv(hidden, hidden, 1, add_self_loops=False)
        self.pert_go_layer2 = SGConv(hidden, hidden, 1, add_self_loops=False)
        self.fuse = MLP([3 * hidden, hidden, hidden], last_layer_act='ReLU')

        # v22: 掩码基因嵌入（用可学习 [MASK] 向量替代未测量基因的 token）
        if mask_train or mask_unmeasured:
            self.mask_emb = nn.Parameter(torch.randn(hidden) * 0.02)

        # v23: 检索式响应迁移 —— δ̂_g = Σ_v a(g,v)·Δ_v（Δ 为已测单基因响应）
        if retrieval:
            self.ret_q = nn.Linear(hidden, hidden)
            self.ret_k = nn.Linear(hidden, hidden)
            self.ret_logit_scale = nn.Parameter(torch.tensor(1.0))
            # v32: 图先验偏置（STRING+GO 相似度作为注意力 logits 的先验）
            self.use_ret_prior = ret_prior_k > 0
            if self.use_ret_prior:
                self.ret_prior_scale = nn.Parameter(torch.tensor(float(ret_prior_w or 1.0)))

        # 掩码 α 注意力
        self.alpha_net = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1), nn.Sigmoid())

        # 解码器 (FiLM 风格，可选逐基因 scale/bias)
        film_in = 3 * hidden + (1 if resp_head else 0) + (1 if retrieval else 0)
        self.film = MLP([film_in, 2 * hidden, hidden, 1],
                        last_layer_act='linear')
        self.per_gene_decode = per_gene_decode
        if per_gene_decode:
            self.dec_w = nn.Parameter(torch.ones(num_genes))
            self.dec_b = nn.Parameter(torch.zeros(num_genes))

        # 响应对齐头 (参考: response-component alignment, bioRxiv 2026.07.24):
        # δ̂_g = tanh(W·d_g) 把先验空间直接映射到扰动响应空间（低秩对齐），
        # 组合按可加方式合成，喂给解码器 —— 未见过基因的响应由其先验经共享对齐得到
        if resp_head:
            if resp_profile == 2:   # 混合: [d_g; GO 功能谱]
                self.resp_head = MLP([hidden + prior_dim, 256, self.num_output],
                                     last_layer_act='linear')
            elif resp_profile == 1:  # 纯 GO 功能谱
                self.resp_head = MLP([prior_dim, 256, self.num_output],
                                     last_layer_act='linear')
            else:
                self.resp_head = nn.Linear(hidden, self.num_output)
        self._resp_aux = None

        # 响应对齐辅助头: 从 d_g 预测该基因的 top-K 响应签名（可选）
        self.aux_response = aux_response
        if aux_response:
            self.aux_weight = aux_weight
            self.aux_head = MLP([hidden, hidden, k_sparse], last_layer_act='linear')

        # α 辅助张量
        if topk is not None:
            self.register_buffer('topk', torch.as_tensor(topk, dtype=torch.long))
        if has_single_gene_data is not None:
            self.register_buffer('has_single',
                                 torch.as_tensor(has_single_gene_data,
                                                 dtype=torch.bool))

    # ── 基因嵌入（一次计算，跨样本共享）────────────────────────────
    def _gene_embeddings(self, mask_ids=None):
        N, H = self.num_genes, self.hidden
        ids = torch.arange(N, device=self.gene_emb.weight.device)
        e = self.gene_emb(ids)
        if mask_ids is not None and len(mask_ids) > 0:
            e = e.clone()
            e[mask_ids.to(e.device)] = self.mask_emb   # 用 [MASK] 替代未测量基因的 token
        e = self.bn_emb(e)
        e = torch.relu(e)

        h = e
        if self.coexpr_ei is not None:
            pos = self.coexpr_layer(self.emb_pos(ids), self.coexpr_ei,
                                    self.coexpr_ew)
            h = h + self.coexpr_weight * pos

        if self.use_ppi:
            ppi_out = h
            for layer in self.ppi_layers:
                ppi_out = layer(ppi_out, self.ppi_ei, self.ppi_ew)
            h = h + torch.clamp(self.lambda_ppi, min=0.0) * ppi_out

        if self.use_go:
            t_emb = self.go_term_emb(
                torch.arange(self.n_go_terms, device=h.device))
            x_all = torch.cat([h, t_emb], dim=0)
            t = self.go_layer1(x_all, self.go_ei)[N:]
            t = torch.relu(t)
            g = self.go_layer2(torch.cat([h, t], dim=0), self.go_ei)[:N]
            h = h + torch.clamp(self.lambda_go, min=0.0) * g

        return self.emb_trans_v2(h)   # [N, H]

    # ── 扰动嵌入: 投影 + PPI/GO 空间扩散（扰动信号沿先验图传播）──────
    def _pert_embeddings(self, h):
        d = self.pert_proj(h)                          # [N,H]
        if self.use_pert_ppi:
            ei = self.diff_ei if self.diff_ei is not None else self.ppi_ei
            ew = self.diff_ew if self.diff_ew is not None else self.ppi_ew
            for layer in self.pert_ppi_layers:
                if self.attn_diff:
                    out = layer(d, ei, ew.unsqueeze(-1))
                else:
                    out = layer(d, ei, ew)
                if self.diff_nores:
                    d = out
                else:
                    d = d + torch.clamp(self.lambda_d, min=0.0) * out
        if self.use_pert_go:
            t_emb = self.go_term_emb(
                torch.arange(self.n_go_terms, device=d.device))
            x_all = torch.cat([d, t_emb], dim=0)
            t = torch.relu(self.pert_go_layer1(x_all, self.go_ei)[self.num_genes:])
            g = self.pert_go_layer2(torch.cat([d, t], dim=0), self.go_ei)[:self.num_genes]
            d = d + torch.clamp(self.lambda_go_d, min=0.0) * g
        return d                                       # [N,H]

    # ── 响应对齐目标（外部监督：已见基因的响应签名）──────────────────
    def set_resp_target(self, resp_target, resp_valid):
        """resp_target: [N,No] max-范数化的单基因扰动响应 δ; resp_valid: [N] bool"""
        self.register_buffer('resp_target',
                             torch.as_tensor(resp_target, dtype=torch.float32))
        self.register_buffer('resp_valid',
                             torch.as_tensor(resp_valid, dtype=torch.bool))

    # ── 响应对齐辅助目标 ───────────────────────────────────────────
    def set_aux_target(self, aux_target, aux_valid):
        self.register_buffer('aux_target',
                             torch.as_tensor(aux_target, dtype=torch.float32))
        self.register_buffer('aux_valid',
                             torch.as_tensor(aux_valid, dtype=torch.bool))

    # ── 检索先验（STRING+GO top-k 相似度）──────────────────────────
    def set_ret_prior(self, prior_idx, prior_w):
        self.register_buffer('prior_idx', torch.as_tensor(prior_idx, dtype=torch.long))
        self.register_buffer('prior_w', torch.as_tensor(prior_w, dtype=torch.float32))

    # ── 检索库: 已测单基因响应 ──────────────────────────────────────
    def set_delta_bank(self, delta_bank, bank_valid):
        """delta_bank: [N,No] 已测单基因响应(未测为0); bank_valid: [N] bool"""
        self.register_buffer('delta_bank',
                             torch.as_tensor(delta_bank, dtype=torch.float32))
        self.register_buffer('bank_valid',
                             torch.as_tensor(bank_valid, dtype=torch.bool))

    # ── 前向 ────────────────────────────────────────────────────────
    def forward(self, x, gids, mask, mask_ids=None):
        """x: [B,No] 基础(ctrl)表达(No=输出基因数); gids: [B,2] 扰动基因索引(-1 填充,
        索引到扩展基因空间); mask: [B,2]"""
        B, N, No = x.shape[0], self.num_genes, self.num_output
        Hd = self.hidden
        if mask_ids is None and self.mask_unmeasured and hasattr(self, 'bank_valid'):
            mask_ids = (~self.bank_valid).nonzero(as_tuple=True)[0]
        h = self._gene_embeddings(mask_ids)  # [N,H]
        d_all = self._pert_embeddings(h)     # [N,H]

        # v23: 检索式响应迁移（仅未见/未测基因用检索；已测基因直接用实测响应）
        delta_hat = None
        if self.retrieval and hasattr(self, 'delta_bank'):
            q = self.ret_q(h)
            k = self.ret_k(h)
            logits = (q @ k.t()) * self.ret_logit_scale / (Hd ** 0.5)
            if getattr(self, 'use_ret_prior', False) and hasattr(self, 'prior_idx'):
                logits = logits.scatter_add(
                    1, self.prior_idx,
                    self.prior_w * torch.clamp(self.ret_prior_scale, min=0.0))
            logits = logits.masked_fill(~self.bank_valid.unsqueeze(0), -1e9)
            attn = torch.softmax(logits, dim=-1)          # [N,N]
            delta_hat = attn @ self.delta_bank            # [N,No]
            delta_hat[self.bank_valid] = self.delta_bank[self.bank_valid]
        self._aux = None
        if self.aux_response and hasattr(self, 'aux_target'):
            aux_pred = self.aux_head(d_all)                        # [N,K]
            v = self.aux_valid
            if v.any():
                self._aux = F.mse_loss(aux_pred[v], self.aux_target[v])

        # 响应对齐: δ̂_g = tanh(W·d_g)，组合按可加方式合成
        resp_c = None
        if self.resp_head_on:
            if self.resp_profile == 2:
                resp_in = torch.cat([d_all, self.prior_profile], dim=-1)
            elif self.resp_profile == 1:
                resp_in = self.prior_profile
            else:
                resp_in = d_all
            resp = torch.tanh(self.resp_head(resp_in))        # [N,No]
            self._resp_aux = None
            if hasattr(self, 'resp_target'):
                v = self.resp_valid
                if v.any():
                    self._resp_aux = F.mse_loss(resp[v], self.resp_target[v])
            resp_slot = torch.gather(
                resp.unsqueeze(0).expand(B, N, No), 1,
                gids.clamp(min=0).unsqueeze(-1).expand(B, 2, No)) \
                * mask.unsqueeze(-1).float()                  # [B,2,No]
            resp_c = resp_slot.sum(dim=1)                     # [B,No] 可加合成

        H = h.unsqueeze(0).expand(B, N, Hd).contiguous()

        # 扰动编码 + 组合融合
        dm = mask.unsqueeze(-1).float()
        d = torch.gather(d_all.unsqueeze(0).expand(B, N, Hd), 1,
                         gids.clamp(min=0).unsqueeze(-1).expand(B, 2, Hd)) * dm
        d_sum = d.sum(dim=1)                                   # [B,H]
        both = (mask[:, 0] & mask[:, 1]).unsqueeze(-1).float()
        d_prod = (d[:, 0] * d[:, 1]) * both
        d_diff = (d[:, 0] - d[:, 1]).abs() * both
        c = self.fuse(torch.cat([d_sum, d_prod, d_diff], dim=-1))  # [B,H]
        H = H + c.unsqueeze(1)

        # 掩码 α: 仅对有单基因训练数据的扰动生效（top-K 索引位于输出基因空间）
        if hasattr(self, 'topk') and mask.any():
            hs = self.has_single
            gids_c = gids.clamp(min=0)
            act = mask & hs[gids_c]
            idx = act.nonzero(as_tuple=False)              # [A,2] (row, slot)
            if idx.shape[0] > 0:
                gid_a = gids_c[idx[:, 0], idx[:, 1]]       # [A]
                tk = self.topk[gid_a]                      # [A,K] (输出空间)
                rows = idx[:, 0].repeat_interleave(self.k_sparse)
                cols = tk.reshape(-1)
                h_k = H[rows, cols].view(-1, self.k_sparse, Hd)
                d_a = torch.gather(d[idx[:, 0]], 1,
                                   idx[:, 1].unsqueeze(-1).unsqueeze(-1)
                                   .expand(-1, 1, Hd)).squeeze(1)   # [A,H]
                feat = torch.cat([h_k,
                                  d_a.unsqueeze(1).expand(-1, self.k_sparse, Hd),
                                  h_k * d_a.unsqueeze(1)], dim=-1)
                alpha = self.alpha_net(feat)               # [A,K,1]
                contrib = alpha * d_a.unsqueeze(1)         # [A,K,H]
                Hf = H.view(B * N, Hd)
                Hf.index_add_(0, rows * N + cols, contrib.reshape(-1, Hd))
                H = Hf.view(B, N, Hd)

        # 解码（仅输出基因）
        Ho = H[:, :No].contiguous()
        Hp = torch.relu(self.bn_pert(Ho.reshape(B * No, Hd))).view(B, No, Hd)
        c_exp = c.unsqueeze(1).expand(B, No, Hd)
        f = torch.cat([Hp, c_exp, Hp * c_exp], dim=-1).reshape(B * No, 3 * Hd)
        if self.resp_head_on:
            f = torch.cat([f, resp_c.reshape(B * No, 1)], dim=-1)
        if delta_hat is not None:
            dslot = torch.gather(
                delta_hat.unsqueeze(0).expand(B, N, No), 1,
                gids.clamp(min=0).unsqueeze(-1).expand(B, 2, No)) \
                * mask.unsqueeze(-1).float()
            dsum = dslot.sum(dim=1)                       # [B,No] 可加合成
            f = torch.cat([f, dsum.reshape(B * No, 1)], dim=-1)
        delta = self.film(f).view(B, No)                   # [B,No]
        if self.per_gene_decode:
            delta = delta * self.dec_w + self.dec_b
        return x + delta

    # ── 组合预测（评估协议）────────────────────────────────────────
    def predict_condition(self, ctrl_expr, gene_ids, mask_ids=None):
        """ctrl_expr: [N]; gene_ids: 扰动基因索引列表 → 预测扰动后表达 [N]"""
        self.eval()
        device = ctrl_expr.device
        gs = gene_ids + [-1] * (2 - len(gene_ids))
        gids = torch.tensor([gs], device=device)
        mask = (gids >= 0)
        with torch.no_grad():
            return self.forward(ctrl_expr.unsqueeze(0), gids, mask,
                                mask_ids=mask_ids)[0]

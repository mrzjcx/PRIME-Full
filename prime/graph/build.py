"""先验图构建（独立实现）:
  - PPI 图: STRING v12, combined_score >= cutoff, 权重 score/1000
  - 共表达图: 训练集含 ctrl 的条件细胞的基因-基因 |Pearson|, 每基因 top-k 邻接
  - GO 二部图: go-basic.obo + goa_human.gaf.gz, 基因--GO term 二部图（祖先传播）
"""
import gzip
import numpy as np
import pandas as pd
import torch


# ─────────────────────────────────────────────────────────────────────
# PPI (STRING)
# ─────────────────────────────────────────────────────────────────────
_ALIAS_SOURCES = ['Ensembl_HGNC_symbol', 'BioMart_HUGO', 'UniProt_GN_Name',
                  'Ensembl_HGNC_prev_symbol', 'Ensembl_HGNC_alias_symbol']


def build_ppi_graph(gene_names, links_path, aliases_path, cutoff=400):
    """返回 (edge_index [2,E], edge_weight [E], adjacency [N,N])（无向）。"""
    gene_set = set(gene_names)
    alias_df = pd.read_csv(aliases_path, sep='\t', compression='gzip',
                           header=None, names=['protein_id', 'alias', 'source'])
    sub = alias_df[alias_df['source'].isin(_ALIAS_SOURCES)
                   & alias_df['alias'].isin(gene_set)]
    sub = sub.sort_values('source').drop_duplicates('protein_id', keep='first')
    protein2gene = dict(zip(sub['protein_id'], sub['alias']))

    links = pd.read_csv(links_path, sep=' ', compression='gzip')
    c1, c2 = links.columns[0], links.columns[1]
    links['g1'] = links[c1].map(protein2gene)
    links['g2'] = links[c2].map(protein2gene)
    links = links[links['g1'].isin(gene_set) & links['g2'].isin(gene_set)
                  & (links['combined_score'] >= cutoff)
                  & (links['g1'] != links['g2'])]

    sym2idx = {g: i for i, g in enumerate(gene_names)}
    adj = torch.zeros(len(gene_names), len(gene_names))
    rows = []
    for _, r in links.iterrows():
        i, j = sym2idx[r['g1']], sym2idx[r['g2']]
        w = float(r['combined_score']) / 1000.0
        adj[i, j] = max(adj[i, j].item(), w)
        adj[j, i] = max(adj[j, i].item(), w)
        rows.append((i, j, w))
        rows.append((j, i, w))
    ei = torch.tensor([(i, j) for i, j, _ in rows], dtype=torch.long).T
    ew = torch.tensor([w for _, _, w in rows], dtype=torch.float32)
    return ei, ew, adj, len(links)


# ─────────────────────────────────────────────────────────────────────
# 共表达图（协议: 训练集单基因+ctrl 条件细胞, |Pearson|, 每基因 top-k, 阈值过滤）
# ─────────────────────────────────────────────────────────────────────
def build_coexpress_graph(dataset, threshold=0.4, k=20, split_name='train'):
    X = dataset.adata.X
    m = dataset.split_mask(split_name)
    conds = dataset.conditions[m]
    use = np.isin(conds, [c for c in np.unique(conds) if 'ctrl' in c])
    X_tr = X[m][use]
    X_tr = X_tr - X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0)
    corr = (X_tr.T @ X_tr) / (X_tr.shape[0] - 1) / np.clip(
        np.outer(std, std), 1e-12, None)
    corr = np.abs(np.nan_to_num(corr, nan=0.0))
    np.fill_diagonal(corr, 0.0)
    N = corr.shape[0]
    idx = np.argsort(corr, axis=1)[:, -(k + 1):]
    val = np.take_along_axis(corr, idx, axis=1)
    srcs, dsts, ws = [], [], []
    for i in range(N):
        for j in range(idx.shape[1]):
            if val[i, j] > threshold:
                srcs.append(idx[i, j]); dsts.append(i); ws.append(val[i, j])
    ei = torch.tensor([srcs, dsts], dtype=torch.long)
    ew = torch.tensor(ws, dtype=torch.float32)
    return ei, ew, corr


def build_go_jaccard_graph(membership, k=20, threshold=0.1):
    """从 GO term 成员矩阵构建基因-基因 Jaccard 相似 top-k 有向稀疏图。

    协议: 每基因保留 Jaccard 相似度最高的 k 个基因, 阈值过滤。
    """
    M = membership  # [N, T] 0/1
    dot = M @ M.T                       # |A∩B|
    rsum = M.sum(dim=1, keepdim=True)   # |A|
    denom = rsum + rsum.T - dot         # |A∪B|
    sim = torch.where(denom > 0, dot / denom.clamp(min=1e-9), torch.zeros_like(dot))
    sim = sim.fill_diagonal_(0.0)
    N = sim.shape[0]
    idx = torch.argsort(sim, dim=1, descending=True)[:, :k]
    val = torch.gather(sim, 1, idx)
    srcs, dsts, ws = [], [], []
    for i in range(N):
        for j in range(k):
            if val[i, j].item() > threshold:
                srcs.append(idx[i, j].item()); dsts.append(i); ws.append(val[i, j].item())
    ei = torch.tensor([srcs, dsts], dtype=torch.long)
    ew = torch.tensor(ws, dtype=torch.float32)
    return ei, ew


def build_topk_ppi_graph(ppi_ei, ppi_ew, k=20):
    """从全 PPI 图构建每基因 STRING 分数 top-k 伙伴的有向稀疏图。

    用于扰动空间扩散："扰动信号优先沿最强物理互作边传播"。
    """
    rows = {}
    for s, d, w in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
        rows.setdefault(s, []).append((d, w))
    srcs, dsts, ws = [], [], []
    for s, lst in rows.items():
        lst.sort(key=lambda x: -x[1])
        for d, w in lst[:k]:
            srcs.append(s); dsts.append(d); ws.append(w)
    ei = torch.tensor([srcs, dsts], dtype=torch.long)
    ew = torch.tensor(ws, dtype=torch.float32)
    return ei, ew


# ─────────────────────────────────────────────────────────────────────
# GO 二部图
# ─────────────────────────────────────────────────────────────────────
def build_go_bipartite(gene_names, obo_path, gaf_path,
                       min_genes_per_term=2, max_terms=8000):
    """返回 (edge_index [2,2E], n_terms)。

    节点编号: 0..N-1 基因, N..N+T-1 GO terms（按覆盖基因数降序截断）。
    """
    import obonet
    g = obonet.read_obo(obo_path)
    N = len(gene_names)
    sym2idx = {s: i for i, s in enumerate(gene_names)}
    gene_set = set(gene_names)

    term2genes = {}
    with gzip.open(gaf_path, 'rt') as f:
        for line in f:
            if line.startswith('!'):
                continue
            parts = line.split('\t')
            if len(parts) < 5:
                continue
            sym, goid = parts[2], parts[4]
            if sym in gene_set and goid.startswith('GO:'):
                term2genes.setdefault(goid, set()).add(sym)

    # 祖先传播（is_a / part_of），仅限注释到的 term；跨 term 缓存
    anc_cache = {}

    def ancestors(term):
        if term in anc_cache:
            return anc_cache[term]
        out = set()
        stack = [term]
        while stack:
            t = stack.pop()
            for p in g.predecessors(t):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        anc_cache[term] = out
        return out

    term2genes_prop = {}
    for t, gs in term2genes.items():
        for a in ancestors(t) | {t}:
            term2genes_prop.setdefault(a, set()).update(gs)

    # 选 term: 覆盖基因数降序，限 max_terms
    ranked = sorted(term2genes_prop.items(),
                    key=lambda kv: (-len(kv[1]), kv[0]))
    selected = [(t, gs) for t, gs in ranked
                if len(gs) >= min_genes_per_term][:max_terms]
    term2id = {t: N + i for i, (t, _) in enumerate(selected)}
    srcs, dsts = [], []
    # 基因→term 成员矩阵（用作每基因的确定性功能谱）
    membership = torch.zeros(N, len(selected), dtype=torch.float32)
    for i, (t, gs) in enumerate(selected):
        for s in gs:
            srcs.append(sym2idx[s]); dsts.append(term2id[t])
            srcs.append(term2id[t]); dsts.append(sym2idx[s])
            membership[sym2idx[s], i] = 1.0
    ei = torch.tensor([srcs, dsts], dtype=torch.long)
    return ei, len(selected), membership

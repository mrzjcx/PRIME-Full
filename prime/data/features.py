"""知识特征与关系图构建（缓存到 graphs/）。

特征（每基因）:
  · STRING node2vec 64 维（外部先验，命中约 51% 基因）
  · 共表达主坐标 64 维（**只用 ctrl 细胞**，与切分无关 → 不存在切分/标签泄漏）
关系图（来自 /workspace/data/prior_knowledge/hetero_graph.pt，基因轴与 Norman var 完全一致）:
  · ppi        STRING PPI（85152 边，权重 0.4~0.999）
  · go_similar GO 语义相似（670772 边，权重 0.1~1.0）
  · pert_interact 已知扰动互作（62 边，慎用；默认不进模型，仅记录）

用法（作为库）:
    from prime.data.features import build_features
    F, graphs = build_features(ds, cache_dir)
"""
import os
import warnings

import numpy as np

warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EMB_H5 = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
HETERO = '/workspace/data/prior_knowledge/hetero_graph.pt'
N_EMB, N_CO = 64, 64


def _zscore_norm(X, zero_rows):
    X = np.asarray(X, np.float64)
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xs[zero_rows] = 0.0
    return Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)


def _graph_smooth(F, graphs, n_genes):
    """一阶图平滑特征：A_ppi·F 与 A_go·F（按边权归一），外加两图度数。
    给线性头直接访问邻居信息（原先只有隐式的非线性传播路径）。"""
    import torch
    outs, degs = [], []
    Fg = torch.as_tensor(F, dtype=torch.float32)
    for rel in ('ppi', 'go_similar'):
        ei, ew = graphs[rel]
        msg = Fg[ei[0]] * ew[:, None]
        agg = torch.zeros_like(Fg).index_add_(0, ei[1], msg)
        deg = torch.zeros(n_genes).index_add_(0, ei[1], ew)
        outs.append((agg / deg.clamp(min=1e-6)[:, None]).numpy())
        degs.append(np.log1p(deg.numpy())[:, None])
    return np.hstack(outs + degs)


def build_features(ds, cache_dir=None, n_ctrl_cells=4000, use_cache=True, augment=False):
    """返回 (F [n_genes, 128], graphs dict)。F 行做 z-score + L2 归一（与 step0e 口径一致）。"""
    os.makedirs(cache_dir, exist_ok=True) if cache_dir else None
    cache = os.path.join(cache_dir, 'feat_v1.npz') if cache_dir else None
    if augment and cache:
        cache = os.path.join(cache_dir, 'feat_v1_aug.npz')
    if cache and use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if int(z['n_genes']) == ds.n_genes and list(z['names']) == list(ds.ext_gene_names):
            return z['F'].astype(np.float32), _load_graphs(ds)
    import h5py
    # ── node2vec ──
    E = np.zeros((ds.n_genes, N_EMB), np.float32)
    with h5py.File(EMB_H5, 'r') as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                E[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:N_EMB]
    no_emb = np.linalg.norm(E, axis=1) < 1e-9
    En = _zscore_norm(E, no_emb)

    # ── 共表达主坐标（只用 ctrl 细胞；ctrl 恒在 train，故与切分无关）──
    ctrl_idx = np.where(ds.control)[0]
    if len(ctrl_idx) > n_ctrl_cells:
        ctrl_idx = ctrl_idx[np.random.RandomState(0).choice(len(ctrl_idx), n_ctrl_cells, replace=False)]
    Z = ds.adata.X[ctrl_idx]
    Z = (Z - Z.mean(0, keepdims=True)) / (Z.std(0) + 1e-8)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_CO, Vt.shape[0])
    full = Vt[:k].T * (S[:k] / np.sqrt(Z.shape[0]))
    Co = np.zeros((ds.n_genes, k), np.float64)
    Co[:ds.n_hvg] = full
    Co = _zscore_norm(Co, np.linalg.norm(Co, axis=1) < 1e-12)

    F = np.hstack([En, Co]).astype(np.float32)
    if augment:
        G = _load_graphs(ds)
        Sm = _graph_smooth(F, G, ds.n_genes)
        # 平滑特征同样 z-score + 归一，避免尺度压过原始特征
        Sz = (Sm - Sm.mean(0, keepdims=True)) / (Sm.std(0, keepdims=True) + 1e-6)
        Sz = Sz / (np.linalg.norm(Sz, axis=1, keepdims=True) + 1e-9)
        F = np.hstack([F, Sz]).astype(np.float32)
    if cache:
        np.savez(cache, F=F, names=np.array(ds.ext_gene_names, dtype=object),
                 n_genes=ds.n_genes)
    return F, _load_graphs(ds)


_GRAPH_CACHE = {}


def _load_graphs(ds):
    key = ds.n_genes
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key]
    import torch
    hg = torch.load(HETERO, weights_only=False)
    names = list(hg['gene'].gene_name)
    pos = {g: i for i, g in enumerate(names)}
    idx = np.array([pos.get(g, -1) for g in ds.ext_gene_names])
    in_graph = idx >= 0
    graphs = {}
    for rel in ('ppi', 'go_similar'):
        ei = hg['gene', rel, 'gene'].edge_index.numpy()
        ew = hg['gene', rel, 'gene'].edge_attr.numpy().reshape(-1)
        keep = in_graph[ei[0]] & in_graph[ei[1]]
        ei, ew = ei[:, keep], ew[keep]
        # 映射到 ds 的基因索引
        ei = idx[ei]
        graphs[rel] = (torch.as_tensor(ei, dtype=torch.long),
                       torch.as_tensor(ew, dtype=torch.float32))
    graphs['in_graph'] = in_graph
    _GRAPH_CACHE[key] = graphs
    return graphs


def pair_scalars(d1, d2):
    """交互头的可解释标量特征（由两基因的**实测/预测**响应计算）。"""
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    add = d1 + d2
    cos = float(np.dot(d1, d2) / max(n1 * n2, 1e-12))
    return np.array([cos, np.linalg.norm(add), n1, n2], np.float32)

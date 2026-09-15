"""PRIME-F 数据加载与批处理（独立实现，仅依赖 scanpy/anndata/numpy/torch）。

输入: Systema 参考格式的 {dataset}_{seed}.h5ad（obs 含 condition/control/split 列）。
训练协议（与已发表基准一致的通用协议）:
  每个扰动细胞配对 1 个随机对照(ctrl)细胞 → (x=ctrl 表达, y=扰动后表达, 扰动基因)
  对照细胞: x = y = 自身。
"""
import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from scipy.stats import pearsonr


def densify(X):
    return np.asarray(X.toarray(), dtype=np.float32) if issparse(X) else \
        np.asarray(X, dtype=np.float32)


class PertDataset:
    """一个 seed 的数据集容器: 张量化 + α 所需 top-K 响应基因 + 参考中心。"""

    def __init__(self, h5ad_path, seed=None, device='cuda:0', split_json=None):
        import anndata
        self.adata = anndata.read_h5ad(h5ad_path)
        self.adata.X = densify(self.adata.X)
        self.seed = seed
        self.device = device
        self.gene_names = np.asarray(self.adata.var['gene_name'].values)
        self.n_hvg = len(self.gene_names)
        # 扩展基因空间: HVG ∪ 所有扰动条件基因（部分扰动基因可能不在 HVG 集中）
        extra, seen = [], set(self.gene_names.tolist())
        for c in np.unique(self.adata.obs['condition'].values):
            for g in c.split('+'):
                if g != 'ctrl' and g not in seen and g not in extra:
                    extra.append(g)
        self.extra_genes = extra
        self.ext_gene_names = np.concatenate(
            [self.gene_names, np.asarray(extra)])
        self.n_genes = len(self.ext_gene_names)
        self.gene2idx = {g: i for i, g in enumerate(self.ext_gene_names)}
        self.conditions = np.asarray(self.adata.obs['condition'].values)
        self.control = np.asarray((self.adata.obs['control'] == 1).values)
        self.split = np.asarray(self.adata.obs['split'].values) \
            if 'split' in self.adata.obs.columns else None
        # 可选：用外部切分 JSON 覆盖（analysis/make_split_v2.py 生成；不修改原 h5ad）
        self.split_json = split_json
        if split_json is not None:
            self.split = self._apply_split_json(split_json)
        # 每个扰动基因的基因索引（扩展空间）
        self.cond_genes = [self._parse(c) for c in self.conditions]
        if extra:
            print(f'  [扩展基因空间] +{len(extra)} 个非 HVG 扰动基因')

    def _parse(self, cond):
        if cond == 'ctrl':
            return []
        return [self.gene2idx[g] for g in cond.split('+') if g != 'ctrl']

    def _apply_split_json(self, split_json):
        """用外部切分 JSON 覆盖 split 列（不写回 h5ad）。带完整性断言。"""
        import json as _json
        with open(split_json) as f:
            rec = _json.load(f)
        m = {}
        for name in ('train', 'val', 'test'):
            for c in rec[name]:
                assert c not in m or m[c] == name, f'条件 {c} 同时出现在 {m[c]} 与 {name}'
                m[c] = name
        out = np.empty(len(self.conditions), dtype=object)
        missing = set()
        for i, c in enumerate(self.conditions):
            if c in m:
                out[i] = m[c]
            else:
                missing.add(c)
                out[i] = 'train'
        assert not missing, f'切分 JSON 未覆盖条件: {sorted(missing)[:5]}'
        out = out.astype(str)
        print(f'  [切分覆盖] {split_json.split("/")[-1]}: '
              f'train={int((out == "train").sum())} val={int((out == "val").sum())} '
              f'test={int((out == "test").sum())}')
        return out

    # ── 参考中心 ────────────────────────────────────────────────────
    def split_mask(self, name):
        return self.split == name

    def ctrl_mean(self, split_name='train'):
        m = self.split_mask(split_name) & self.control
        return self.adata.X[m].mean(axis=0).astype(np.float32)

    def pert_centroid(self, split_name='train'):
        """训练集各扰动条件质心的均值 (Systema O_pert)。"""
        m = self.split_mask(split_name) & (~self.control)
        conds = np.unique(self.conditions[m])
        means = []
        for c in conds:
            cm = m & (self.conditions == c)
            means.append(self.adata.X[cm].mean(axis=0))
        return np.mean(np.stack(means), axis=0).astype(np.float32)

    # ── α 所需的单基因响应统计（仅用训练集）──────────────────────────
    def single_gene_stats(self, k_sparse=100, min_cells=5, split_name='train',
                          rng_seed=0):
        """返回 (topk_idx, has_single_gene_data, delta_matrix)。

        topk_idx[g]  = 基因 g 扰动时响应最强的 top-K 基因（按 |Δ| 排序）
        has_single_gene_data[g] = 基因 g 是否有训练集单基因扰动条件
        """
        m = self.split_mask(split_name)
        ctrl_mean = self.ctrl_mean(split_name)
        delta = np.full((self.n_genes, self.n_hvg), np.nan, dtype=np.float32)
        valid = np.zeros(self.n_genes, dtype=bool)
        # 同一基因可能有多个单基因条件（如 'X+ctrl' 与 'ctrl+X'）→ 细胞数加权平均
        acc = np.zeros((self.n_genes, self.n_hvg), dtype=np.float64)
        wsum = np.zeros(self.n_genes, dtype=np.float64)
        for cond in np.unique(self.conditions[m & ~self.control]):
            gs = self._parse(cond)
            if len(gs) != 1:
                continue
            g = gs[0]
            cm = m & (self.conditions == cond)
            n_cells = int(cm.sum())
            if n_cells < min_cells:
                continue
            acc[g] += (self.adata.X[cm].mean(axis=0) - ctrl_mean) * n_cells
            wsum[g] += n_cells
            valid[g] = True
        with np.errstate(invalid='ignore', divide='ignore'):
            delta[valid] = (acc[valid] / wsum[valid, None]).astype(np.float32)
        rng = np.random.RandomState(rng_seed)
        topk = np.zeros((self.n_genes, k_sparse), dtype=np.int64)
        for g in range(self.n_genes):
            if valid[g]:
                topk[g] = np.argsort(np.abs(delta[g]))[-k_sparse:]
            else:
                topk[g] = rng.choice(self.n_hvg, k_sparse, replace=False)
        return topk, valid, delta

    # ── 批数据构建 ──────────────────────────────────────────────────
    def build_tensors(self, split_name, ctrl_pair_seed=0, include_ctrl=True):
        """构造 (X, Y, gids, masks)。gids: [n,2] 扰动基因索引，-1 填充。

        ctrl 配对源: 全部 ctrl 细胞（ctrl 条件仅存在于 train split）。
        """
        m = self.split_mask(split_name)
        cell_idx = np.where(m)[0]
        ctrl_idx = np.where(self.control)[0]
        rng = np.random.RandomState(ctrl_pair_seed)
        Xs, Ys, gids = [], [], []
        for i in cell_idx:
            gs = self.cond_genes[i]
            if not gs:
                if not include_ctrl:
                    continue
                Xs.append(self.adata.X[i]); Ys.append(self.adata.X[i])
            else:
                Xs.append(self.adata.X[rng.choice(ctrl_idx)])
                Ys.append(self.adata.X[i])
            gids.append(gs + [-1] * (2 - len(gs)))
        X = torch.tensor(np.stack(Xs), dtype=torch.float32, device=self.device)
        Y = torch.tensor(np.stack(Ys), dtype=torch.float32, device=self.device)
        G = torch.tensor(np.asarray(gids, dtype=np.int64), device=self.device)
        M = (G >= 0)
        return X, Y, G, M


def condition_mean_preds(dataset, conditions, model, k_sparse=100):
    """对每个测试条件从 ctrl 均值预测扰动后表达（返回 dict cond→vector）。"""
    x = torch.tensor(dataset.ctrl_mean('train'), dtype=torch.float32,
                     device=dataset.device)
    preds = {}
    with torch.no_grad():
        for c in conditions:
            gs = dataset._parse(c)
            gids = torch.tensor([gs + [-1] * (2 - len(gs))],
                                device=dataset.device).unsqueeze(0)
            mask = (gids >= 0)
            p = model(x.unsqueeze(0), gids, mask)[0]
            preds[c] = p.cpu().numpy()
    return preds


def val_metric(dataset, conditions, preds, ref='ctrl'):
    """每个条件 (pred-ref) vs (true-ref) 的 Pearson 均值。ref: ctrl / pert。"""
    ref_vec = dataset.ctrl_mean('train') if ref == 'ctrl' else dataset.pert_centroid('train')
    scores = []
    for c in conditions:
        m = dataset.split_mask('val') & (dataset.conditions == c)
        if m.sum() == 0:
            continue
        true = dataset.adata.X[m].mean(axis=0)
        p, t = preds[c] - ref_vec, true - ref_vec
        if np.std(p) < 1e-10 or np.std(t) < 1e-10:
            scores.append(0.0)
        else:
            scores.append(float(pearsonr(p, t)[0]))
    return float(np.mean(scores)) if scores else 0.0

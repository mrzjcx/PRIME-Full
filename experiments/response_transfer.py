"""v25: 描述符→响应 Ridge 映射（SLIM 式）+ 与检索迁移的门控融合

参考:
  - SLIM (bioRxiv 2026.08.07.743481): Y = G @ W @ P.T + b, P = STRING node2vec 嵌入, 闭式 Ridge
  - ResponseDecomposition (bioRxiv 2026.07.24.740459): 响应对齐 + 低秩
  - KG-Reasoning-LLM (arXiv 2606.08816): 邻居实测 Δ 加权检索（已实现于 retrieval_transfer.py）

本脚本:
  1) Ridge: 用基因描述符（STRING node2vec 64 维 [+GO 成员]）闭式回归实测单基因 Δ
  2) 检索: STRING+GO 邻居实测 Δ 加权平均（来自 retrieval_transfer.py 的逻辑）
  3) 门控融合: gate = min(1, n_measured_neighbors / gate_k)
       Δ̂_g = gate·Δ̂_retrieval(g) + (1-gate)·Δ̂_ridge(g)
  4) 组合: 加性 + 可选邻居对交互项
"""
import argparse, os, sys, glob, json
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR, OUT_DIR
from prime.graph.build import build_ppi_graph
from prime.config import PPI_LINKS, PPI_ALIASES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRING_EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='norman2019')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--k', type=int, default=20)
ap.add_argument('--alpha', type=float, default=0.5, help='combo 相似度中 STRING 权重')
ap.add_argument('--ridge-alpha', type=float, default=1.0)
ap.add_argument('--use-go', type=int, default=1, help='描述符是否拼接 GO 成员（SVD 压缩）')
ap.add_argument('--gate-k', type=float, default=3.0, help='门控饱和邻居数（越小越信检索）')
ap.add_argument('--interaction', type=int, default=0)
ap.add_argument('--data-dir', default=DATA_DIR)
ap.add_argument('--tag', default='v25')
ap.add_argument('--ppi-spectral', type=int, default=0, help='加入 PPI 图谱坐标描述符')
ap.add_argument('--ctrl-stats', type=int, default=0, help='加入对照表达统计描述符')
ap.add_argument('--template-removed', type=int, default=0, help='Ridge 目标改为去模板残差')
ap.add_argument('--knn-emb', type=int, default=0, help='额外: STRING 嵌入空间 kNN 响应迁移作为融合分量')
ap.add_argument('--knn-k', type=int, default=15)
ap.add_argument('--knn-w', type=float, default=0.5, help='kNN 分量融合权重')
args = ap.parse_args()

subdir, display = {'norman2019': ('norman2019', 'Norman2019'),
                   'adamson2016': ('adamson2016', 'Adamson2016'),
                   'reploglek562': ('replogle_k562', 'ReplogleK562'),
                   'dixitcombo': ('DixitCombo', 'DixitCombo')}[args.dataset]
h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset}_{args.seed}.h5ad')
if not os.path.exists(h5ad):
    h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset.lower()}_{args.seed}.h5ad')

ds = PertDataset(h5ad, seed=args.seed, device='cpu')
N, No = ds.n_genes, ds.n_hvg
ctrl_mean = ds.ctrl_mean('train')
topk, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
measured = np.where(has_single)[0]
print(f'已测单基因: {len(measured)}')

# ── 基因描述符: STRING node2vec (+GO) ──
import h5py
emb = None
if os.path.exists(STRING_EMB):
    with h5py.File(STRING_EMB, 'r') as f:
        keys = list(f.keys())
        # SLIM 的 h5 结构: 逐基因 dataset 或 键值表
        def _get(g):
            if g in f:
                return np.asarray(f[g][:], dtype=np.float32)
            return None
        vecs = {g: _get(g) for g in ds.ext_gene_names}
    dim = next((v.shape[-1] for v in vecs.values() if v is not None), 64)
    X = np.zeros((N, dim), np.float32)
    n_missing = 0
    for i, g in enumerate(ds.ext_gene_names):
        v = vecs.get(g)
        if v is None:
            n_missing += 1
        else:
            X[i] = v.reshape(-1)[:dim]
    print(f'STRING 嵌入: {dim} 维, 缺失 {n_missing}/{N} 个基因（缺失置零）')
else:
    raise SystemExit(f'缺少 SLIM STRING 嵌入文件: {STRING_EMB}')

# GO 成员（SVD 压缩）
# 注意: mem 必须在 use_go=0 时也保持已定义（下游邻居/交互项构造会引用它），
#       否则 `--use-go 0` 会在第 166 行抛 NameError（2026-09-11 审计发现并修复）。
mem = None
if args.use_go:
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
        obj = torch.load(c)
        if isinstance(obj, tuple) and len(obj) == 3 and obj[2] is not None and obj[2].shape[0] == N:
            print(f'GO 缓存: {os.path.basename(c)}')
            mem = obj[2].float().numpy(); break
    if mem is not None:
        from numpy.linalg import svd
        k_go = min(32, mem.shape[1] - 1)
        U, S, Vt = svd(mem - mem.mean(0, keepdims=True), full_matrices=False)
        Xgo = (U[:, :k_go] * S[:k_go]).astype(np.float32)
        X = np.concatenate([X, Xgo], axis=1)
        print(f'GO 描述符: +{k_go} 维（SVD）')

# ── PPI 图（描述符与邻居共用）──
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
    if f'_{N}_' in os.path.basename(c):
        ppi_ei, ppi_ew = torch.load(c); break
else:
    ppi_ei, ppi_ew, _, _ = build_ppi_graph(ds.ext_gene_names, PPI_LINKS, PPI_ALIASES, cutoff=400)

# PPI 谱坐标（对全基因有定义）
if args.ppi_spectral:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh
    rows_ = np.concatenate([ppi_ei[0].numpy(), ppi_ei[1].numpy()])
    cols_ = np.concatenate([ppi_ei[1].numpy(), ppi_ei[0].numpy()])
    vals_ = np.concatenate([ppi_ew.numpy(), ppi_ew.numpy()])
    A = coo_matrix((vals_, (rows_, cols_)), shape=(N, N)).tocsr()
    deg = np.asarray(A.sum(1)).ravel() + 1e-9
    Dm = 1.0 / np.sqrt(deg)
    An = coo_matrix((vals_ * Dm[rows_] * Dm[cols_], (rows_, cols_)), shape=(N, N)).tocsr()
    k_sp = 32
    lam, V = eigsh(An, k=k_sp, which='LM')
    order = np.argsort(-np.abs(lam))
    V = V[:, order] * lam[order]
    X = np.concatenate([X, V.astype(np.float32)], axis=1)
    print(f'PPI 谱坐标: +{k_sp} 维')

# 对照表达统计（均值/标准差/检出率）
if args.ctrl_stats:
    m_ctrl = ds.split_mask('train') & ds.control
    Xc = ds.adata.X[m_ctrl]
    stats = np.stack([Xc.mean(0), Xc.std(0), (Xc > 0).mean(0)], axis=1)[:ds.n_hvg]
    stats_full = np.zeros((N, 3), np.float32)
    stats_full[:ds.n_hvg] = stats
    X = np.concatenate([X, stats_full], axis=1)
    print('对照表达统计: +3 维')

# 标准化
mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
Xs = (X - mu) / sd

# ── 闭式 Ridge: X_measured → Δ_measured ──
Xm = Xs[measured]
Ym = bank[measured]
template_vec = None
if args.template_removed:
    template_vec = ds.pert_centroid('train') - ctrl_mean
    Ym = Ym - template_vec[None, :]
    print('Ridge 目标: 去模板残差')
A = Xm.T @ Xm + args.ridge_alpha * np.eye(Xm.shape[1], dtype=np.float32)
W = np.linalg.solve(A, Xm.T @ Ym)              # [d, No]
ridge_pred = Xs @ W                            # [N, No]
if template_vec is not None:
    ridge_pred = ridge_pred + template_vec[None, :]
print(f'Ridge: {Xm.shape[1]} 维描述符 → {No} 维响应, 参数量 {W.size}')

# ── 邻居（STRING + GO-Jaccard）──
nbrs = {}
for s, d, w in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
    nbrs.setdefault(s, []).append((d, w))

go_nbrs = {}
if mem is not None:
    memf = torch.as_tensor(mem)
    inter = memf @ memf.t()
    rs = memf.sum(1, keepdim=True); union = rs + rs.t() - inter
    sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
    sim.fill_diagonal_(0)
    kk = min(args.k, N - 1)
    idx = torch.argsort(sim, dim=1, descending=True)[:, :kk]
    val = torch.gather(sim, 1, idx)
    for i in range(N):
        go_nbrs[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(kk) if val[i, j] > 0.02]

def merged(g):
    sw = {}
    for v, w in nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + args.alpha * w
    for v, w in go_nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + (1 - args.alpha) * w
    return sorted(sw.items(), key=lambda x: -x[1])

meas_set = set(measured.tolist())
n_meas_nbr = np.zeros(N, np.int32)
for g in range(N):
    n_meas_nbr[g] = sum(1 for v, _ in merged(g) if v in meas_set)

def retrieval(g, k=20):
    lst = [(v, w) for v, w in merged(g) if v in meas_set][:k]
    if not lst:
        return None
    ws = np.array([w for _, w in lst], np.float32)
    bs = np.stack([bank[v] for v, _ in lst])
    return (bs * ws[:, None]).sum(0) / ws.sum()

# ── 可选: STRING 嵌入空间 kNN 响应迁移 ──
knn_pred = None
if args.knn_emb:
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
    Xm_n = Xn[measured]
    knn_pred = np.zeros((N, No), np.float32)
    kk = args.knn_k
    for g in range(N):
        if g in meas_set:
            knn_pred[g] = bank[g]; continue
        sim = Xm_n @ Xn[g]
        top = np.argsort(-sim)[:kk]
        w = np.clip(sim[top], 0, None) ** 3
        if w.sum() < 1e-9:
            knn_pred[g] = ridge_pred[g]
        else:
            knn_pred[g] = (bank[measured[top]] * w[:, None]).sum(0) / w.sum()
    print('STRING 嵌入 kNN 预测已生成')

# ── 门控融合 ──
delta_hat = np.zeros((N, No), np.float32)
n_ret = n_gate = 0
for g in range(N):
    if g in meas_set:
        delta_hat[g] = bank[g]; continue
    r = retrieval(g)
    gate = min(1.0, n_meas_nbr[g] / max(args.gate_k, 1e-6))
    if r is None:
        delta_hat[g] = ridge_pred[g]; n_gate += 1
    else:
        delta_hat[g] = gate * r + (1 - gate) * ridge_pred[g]
        if gate > 0: n_ret += 1
    if knn_pred is not None:
        delta_hat[g] = (1 - args.knn_w) * delta_hat[g] + args.knn_w * knn_pred[g]
print(f'融合: 检索主导 {n_ret} 基因, Ridge 回退 {n_gate} 基因, 门控平均 '
      f'{np.mean([min(1, n_meas_nbr[g]/args.gate_k) for g in range(N) if g not in meas_set]):.2f}')

# ── 组合残差（交互项）──
combo_resid = {}
if args.interaction:
    m_tr = ds.split_mask('train') & (~ds.control)
    for c in np.unique(ds.conditions[m_tr]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2: continue
        gi = [ds.gene2idx[g] for g in gs]
        if not all(has_single[g] for g in gi): continue
        cm = m_tr & (ds.conditions == c)
        if cm.sum() < 5: continue
        d_ij = ds.adata.X[cm].mean(axis=0) - ctrl_mean
        combo_resid[(min(gi), max(gi))] = d_ij - bank[gi[0]] - bank[gi[1]]

# ── 预测 ──
train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]))
test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')]) if c != 'ctrl']
rows, gts, ntr = [], {}, {}
for c in test_conds:
    gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
    d_hat = delta_hat[gs].sum(0)
    if args.interaction and len(gs) == 2:
        acc_num = acc_den = 0.0
        for i, wi in merged(gs[0])[:args.k]:
            for j, wj in merged(gs[1])[:args.k]:
                key = (min(i, j), max(i, j))
                if key in combo_resid:
                    w = wi * wj
                    acc_num += w * combo_resid[key]; acc_den += w
        if acc_den > 0:
            d_hat = d_hat + acc_num / acc_den
    pred = ctrl_mean + d_hat
    m = (ds.split == 'test') & (ds.conditions == c)
    n = sum(1 for g in c.split('+') if g != 'ctrl'
            and (f'{g}+ctrl' in train_conds or f'ctrl+{g}' in train_conds))
    rows.append([c, n] + pred.tolist()); gts[c] = ds.adata.X[m].mean(axis=0); ntr[c] = n

cols = ['condition', 'n_train'] + list(ds.gene_names)
pd.DataFrame(rows, columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.tag}_post-pred.csv'), index=False)
pd.DataFrame([[c, ntr[c]] + gts[c].tolist() for c in test_conds], columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.tag}_post-gt.csv'), index=False)

# ── 评估 ──
pert_mean = ds.pert_centroid('train')
recs = []
for r in rows:
    c = r[0]; pred = np.array(r[2:], float); gt = gts[c]
    def pc(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return 0.0 if np.std(a) < 1e-10 or np.std(b) < 1e-10 else float(pearsonr(a, b)[0])
    recs.append(dict(condition=c, n_train=r[1],
                     corr_all=pc(pred - ctrl_mean, gt - ctrl_mean),
                     corr_all_allpert=pc(pred - pert_mean, gt - pert_mean)))
edf = pd.DataFrame(recs)
print(f'\n===== {args.tag} binary ({display} seed{args.seed}) =====')
print(f"2-gene all : corr_all_allpert={edf[edf.n_train>0].corr_all_allpert.mean():.3f}")
for n in sorted(edf.n_train.unique()):
    sub = edf[edf.n_train == n]
    print(f"  {n}-seen   : corr_all_allpert={sub.corr_all_allpert.mean():.3f}")
edf.to_csv(os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.tag}_eval.csv'), index=False)

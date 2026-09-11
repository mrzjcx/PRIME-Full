"""分解检索通路各分量对某个条件的贡献（用于解释"检索如何工作"）。

用法: python3 analysis/trace_components.py --seed 0 --condition MAP2K3+MAP2K6
"""
import argparse, os, sys, glob
import numpy as np
import pandas as pd
import torch
import h5py
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--condition', default='MAP2K3+MAP2K6')
ap.add_argument('--alpha', type=float, default=0.5)
ap.add_argument('--k', type=int, default=20)
ap.add_argument('--knn-k', type=int, default=15)
ap.add_argument('--knn-w', type=float, default=0.85)
ap.add_argument('--gate-k', type=float, default=1.0)
ap.add_argument('--ridge-alpha', type=float, default=1.0)
args = ap.parse_args()

ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{args.seed}.h5ad',
                 seed=args.seed, device='cpu')
N, No = ds.n_genes, ds.n_hvg
ctrl_mean = ds.ctrl_mean('train'); pert_mean = ds.pert_centroid('train')
m_tr = ds.split_mask('train') & (~ds.control)
_, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
measured = np.where(has_single)[0]; meas_set = set(measured.tolist())

# 描述符
vecs = np.zeros((N, 64), np.float32)
with h5py.File(os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')) as f:
    for i, g in enumerate(ds.ext_gene_names):
        if g in f:
            vecs[i] = np.asarray(f[g][:], dtype=np.float32)
go_mem = None
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
    obj = torch.load(c)
    if isinstance(obj, tuple) and len(obj) == 3 and obj[2] is not None and obj[2].shape[0] == N:
        go_mem = obj[2].float(); break
X = vecs.copy()
if go_mem is not None:
    gm = go_mem.numpy()
    U, S, _ = np.linalg.svd(gm - gm.mean(0, keepdims=True), full_matrices=False)
    X = np.concatenate([X, (U[:, :32] * S[:32]).astype(np.float32)], axis=1)
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
    if f'_{N}_' in os.path.basename(c):
        ppi_ei, ppi_ew = torch.load(c); break
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
r_ = np.concatenate([ppi_ei[0].numpy(), ppi_ei[1].numpy()])
c_ = np.concatenate([ppi_ei[1].numpy(), ppi_ei[0].numpy()])
v_ = np.concatenate([ppi_ew.numpy(), ppi_ew.numpy()])
A = coo_matrix((v_, (r_, c_)), shape=(N, N)).tocsr()
deg = np.asarray(A.sum(1)).ravel() + 1e-9
Dm = 1.0 / np.sqrt(deg)
An = coo_matrix((v_ * Dm[r_] * Dm[c_], (r_, c_)), shape=(N, N)).tocsr()
lam, V = eigsh(An, k=32, which='LM')
X = np.concatenate([X, (V * lam).astype(np.float32)], axis=1)
# 对照表达统计（与 response_transfer.py 一致）
m_ctrl = ds.split_mask('train') & ds.control
Xc = ds.adata.X[m_ctrl]
stats_full = np.zeros((N, 3), np.float32)
stats_full[:ds.n_hvg] = np.stack([Xc.mean(0), Xc.std(0), (Xc > 0).mean(0)], axis=1)
X = np.concatenate([X, stats_full], axis=1)
Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
template_vec = pert_mean - ctrl_mean
Xm = Xs[measured]; Ym = bank[measured] - template_vec[None, :]
W = np.linalg.solve(Xm.T @ Xm + args.ridge_alpha * np.eye(Xm.shape[1], dtype=np.float32),
                    Xm.T @ Ym)
ridge_pred = Xs @ W + template_vec[None, :]
Xm_n = Xn[measured]

# 邻居
nbrs = {}
for s_, d_, w_ in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
    nbrs.setdefault(s_, []).append((d_, w_))
go_nbrs = {}
if go_mem is not None:
    mem = go_mem
    inter = mem @ mem.t(); rs = mem.sum(1, keepdim=True)
    union = rs + rs.t() - inter
    sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
    sim.fill_diagonal_(0)
    idx = torch.argsort(sim, 1, descending=True)[:, :20]
    val = torch.gather(sim, 1, idx)
    for i in range(N):
        go_nbrs[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02]

def merged(g):
    sw = {}
    for v, w in nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + args.alpha * w
    for v, w in go_nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + (1 - args.alpha) * w
    return sorted(sw.items(), key=lambda x: -x[1])

n_meas_nbr = np.array([sum(1 for v, _ in merged(g) if v in meas_set) for g in range(N)])

def retrieval(g):
    lst = [(v, w) for v, w in merged(g) if v in meas_set][:args.k]
    if not lst:
        return None
    ws = np.array([w for _, w in lst], np.float32)
    bs = np.stack([bank[v] for v, _ in lst])
    return (bs * ws[:, None]).sum(0) / ws.sum()

knn_pred = np.zeros((N, No), np.float32)
for g in range(N):
    if g in meas_set:
        knn_pred[g] = bank[g]; continue
    s_ = Xm_n @ Xn[g]
    top = np.argsort(-s_)[:args.knn_k]
    w = np.clip(s_[top], 0, None) ** 3
    knn_pred[g] = ((bank[measured[top]] * w[:, None]).sum(0) / w.sum()
                   if w.sum() > 1e-9 else ridge_pred[g])

delta_hat = np.zeros((N, No), np.float32)
for g in range(N):
    if g in meas_set:
        delta_hat[g] = bank[g]; continue
    r = retrieval(g)
    gate = min(1.0, n_meas_nbr[g] / max(args.gate_k, 1e-6))
    delta_hat[g] = ridge_pred[g] if r is None else gate * r + (1 - gate) * ridge_pred[g]

combo_resid = {}
for c in np.unique(ds.conditions[m_tr]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) != 2:
        continue
    gi = [ds.gene2idx[g] for g in gs]
    if not all(has_single[g] for g in gi):
        continue
    cm = m_tr & (ds.conditions == c)
    if cm.sum() < 5:
        continue
    combo_resid[(min(gi), max(gi))] = (ds.adata.X[cm].mean(axis=0) - ctrl_mean
                                       - bank[gi[0]] - bank[gi[1]])

cond = args.condition
genes = [ds.gene2idx[g] for g in cond.split('+') if g != 'ctrl']
m_te = ds.split_mask('test') & (ds.conditions == cond)
gt = ds.adata.X[m_te].mean(axis=0)

def r_of(pred_vec):
    """输入为"完整预测（扰动后表达）"，返回 corr_all_allpert"""
    a, b = np.asarray(pred_vec, float) - pert_mean, gt - pert_mean
    return pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0


def r_delta(delta_ctrl):
    """输入为 ctrl 参考的 Δ̂；评估用 pert 参考 → 需减去模板 (μ_pert − μ_ctrl)"""
    a, b = np.asarray(delta_ctrl, float) - template_vec, gt - pert_mean
    return pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0

g_ret = np.stack([retrieval(g) if retrieval(g) is not None else ridge_pred[g] for g in genes]).sum(0)
g_ridge = ridge_pred[genes].sum(0)
g_knn = np.stack([knn_pred[g] for g in genes]).sum(0)
g_gate = delta_hat[genes].sum(0)
acc_num = acc_den = 0.0
for i, wi in merged(genes[0])[:args.k]:
    for j, wj in merged(genes[1])[:args.k]:
        key = (min(i, j), max(i, j))
        if key in combo_resid:
            w = wi * wj; acc_num += w * combo_resid[key]; acc_den += w
g_inter = acc_num / acc_den if acc_den > 0 else 0.0
# 真实实现顺序: 逐基因 (1-w)*gate_mix + w*knn → 求和 → + 交互项
g_final = (1 - args.knn_w) * g_gate + args.knn_w * g_knn + g_inter

print(f'条件 {cond}（seed{args.seed}）各分量与真值的 corr_all_allpert：')
for name, vec in [('① 图邻居检索（加性合成）', g_ret),
                  ('② Ridge 描述符回退（加性）', g_ridge),
                  ('③ 嵌入空间 kNN（加性）', g_knn),
                  ('④ 门控混合 ①/② ', g_gate),
                  ('⑤ 交互项（邻居对组合残差）', g_inter),
                  ('⑥ ④+⑤', g_gate + g_inter),
                  (f'⑦ 最终检索 = {1-args.knn_w:.2f}×⑥ + {args.knn_w:.2f}×③', g_final)]:
    print(f'  {name:36s}: r = {r_delta(vec):+.3f}')
try:
    v31 = pd.read_csv(os.path.join(ROOT, f'results/Norman2019_{args.seed}_v31_post-pred.csv'),
                      index_col=0)
    cols = [c for c in v31.columns if c != 'n_train']
    print(f'  {"⑧ v31 文件值（核对）":36s}: r = '
          f'{r_of(v31.loc[cond, cols].values.astype(float)):+.3f}')
except Exception as e:
    print('  读取 v31 CSV 失败:', e)

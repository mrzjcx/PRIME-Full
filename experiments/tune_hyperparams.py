"""伪验证超参选择: 在训练集内部模拟"未见基因"选择检索通路超参（避免在测试集上调参）。

结构:
  prepare(seed, frac) → 一次性构建描述符/Ridge/邻居/留出基因
  grid_search(...)    → 快速遍历超参组合 (alpha, k, knn_k, knn_w, gate_k)

用法: python3 experiments/tune_hyperparams.py --seed 0 --repeats 3
"""
import argparse, os, sys, glob, itertools, time
import numpy as np
import pandas as pd
import torch
import h5py
from scipy.stats import pearsonr
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='norman2019')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--frac', type=float, default=0.25)
ap.add_argument('--repeats', type=int, default=3)
ap.add_argument('--data-dir', default=DATA_DIR)
args = ap.parse_args()

subdir, display = {'norman2019': ('norman2019', 'Norman2019')}[args.dataset]
ds = PertDataset(os.path.join(args.data_dir, subdir, f'{args.dataset}_{args.seed}.h5ad'),
                 seed=args.seed, device='cpu')
N, No = ds.n_genes, ds.n_hvg
ctrl_mean = ds.ctrl_mean('train')
_, has_single_all, _ = ds.single_gene_stats(k_sparse=100)
measured_all = np.where(has_single_all)[0]
m_tr = ds.split_mask('train') & (~ds.control)
conds_tr = list(np.unique(ds.conditions[m_tr]))
print(f'已测单基因 {len(measured_all)} 个; 训练条件 {len(conds_tr)} 个', flush=True)

# ── 一次性资源 ──
t0 = time.time()
vecs = np.zeros((N, 64), np.float32)
with h5py.File(os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')) as f:
    for i, g in enumerate(ds.ext_gene_names):
        if g in f:
            vecs[i] = np.asarray(f[g][:], dtype=np.float32)
go_mem = None
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
    obj = torch.load(c)
    if isinstance(obj, tuple) and len(obj) == 3 and obj[2] is not None and obj[2].shape[0] == N:
        go_mem = obj[2].float().numpy(); break
ppi = None
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
    if f'_{N}_' in os.path.basename(c):
        ppi = torch.load(c); break
ppi_ei, ppi_ew = ppi

X = vecs.copy()
if go_mem is not None:
    U, S, _ = np.linalg.svd(go_mem - go_mem.mean(0, keepdims=True), full_matrices=False)
    X = np.concatenate([X, (U[:, :32] * S[:32]).astype(np.float32)], axis=1)
r_ = np.concatenate([ppi_ei[0].numpy(), ppi_ei[1].numpy()])
c_ = np.concatenate([ppi_ei[1].numpy(), ppi_ei[0].numpy()])
v_ = np.concatenate([ppi_ew.numpy(), ppi_ew.numpy()])
A = coo_matrix((v_, (r_, c_)), shape=(N, N)).tocsr()
deg = np.asarray(A.sum(1)).ravel() + 1e-9
Dm = 1.0 / np.sqrt(deg)
An = coo_matrix((v_ * Dm[r_] * Dm[c_], (r_, c_)), shape=(N, N)).tocsr()
lam, V = eigsh(An, k=32, which='LM')
X = np.concatenate([X, (V * lam).astype(np.float32)], axis=1)
mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
Xs = (X - mu) / sd
Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)

nbrs_str = {}
for s_, d_, w_ in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
    nbrs_str.setdefault(s_, []).append((d_, w_))
nbrs_go = {}
if go_mem is not None:
    memf = torch.as_tensor(go_mem)
    inter = memf @ memf.t(); rs = memf.sum(1, keepdim=True)
    union = rs + rs.t() - inter
    sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
    sim.fill_diagonal_(0)
    kk = 20
    idx = torch.argsort(sim, 1, descending=True)[:, :kk]
    val = torch.gather(sim, 1, idx)
    for i in range(N):
        nbrs_go[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(kk) if val[i, j] > 0.02]
print(f'描述符/邻居准备完成 ({time.time()-t0:.0f}s)', flush=True)


def build_bank(keep):
    bank = np.zeros((N, No), np.float32); valid = np.zeros(N, bool)
    acc = np.zeros((N, No)); wsum = np.zeros(N)
    for c in conds_tr:
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 1:
            continue
        gi = ds.gene2idx[gs[0]]
        if gi not in keep:
            continue
        cm = m_tr & (ds.conditions == c); n = int(cm.sum())
        if n < 5:
            continue
        acc[gi] += (ds.adata.X[cm].mean(axis=0) - ctrl_mean) * n
        wsum[gi] += n; valid[gi] = True
    bank[valid] = (acc[valid] / wsum[valid, None]).astype(np.float32)
    return bank, valid


def merged(g, alpha):
    sw = {}
    for v2, w2 in nbrs_str.get(g, []):
        sw[v2] = sw.get(v2, 0.0) + alpha * w2
    for v2, w2 in nbrs_go.get(g, []):
        sw[v2] = sw.get(v2, 0.0) + (1 - alpha) * w2
    return sorted(sw.items(), key=lambda x: -x[1])


def evaluate(bank, valid, held, alpha, k, knn_k, knn_w, gate_k):
    meas = np.where(valid)[0]
    ms = set(meas.tolist())
    Xm = Xs[meas]; Ym = bank[meas]
    W = np.linalg.solve(Xm.T @ Xm + np.eye(Xm.shape[1], dtype=np.float32), Xm.T @ Ym)
    ridge = Xs @ W
    Xm_n = Xn[meas]
    n_meas = np.array([sum(1 for v2, _ in merged(g, alpha) if v2 in ms) for g in range(N)])
    # 留出基因的单基因条件真值
    truth = {}
    for g in held:
        for c in conds_tr:
            gs = [x for x in c.split('+') if x != 'ctrl']
            if len(gs) == 1 and ds.gene2idx[gs[0]] == g:
                cm = m_tr & (ds.conditions == c)
                if cm.sum() >= 5:
                    truth[g] = ds.adata.X[cm].mean(axis=0)
    scores = []
    for g, gt in truth.items():
        lst = [(v2, w2) for v2, w2 in merged(g, alpha) if v2 in ms][:k]
        if lst:
            ws = np.array([w2 for _, w2 in lst], np.float32)
            bs = np.stack([bank[v2] for v2, _ in lst])
            base = (bs * ws[:, None]).sum(0) / ws.sum()
            gate = min(1.0, n_meas[g] / max(gate_k, 1e-6))
            pred = gate * base + (1 - gate) * ridge[g]
        else:
            pred = ridge[g]
        if knn_w > 0:
            s_ = Xm_n @ Xn[g]
            top = np.argsort(-s_)[:knn_k]
            w2 = np.clip(s_[top], 0, None) ** 3
            knn = (bank[meas[top]] * w2[:, None]).sum(0) / max(w2.sum(), 1e-9)
            pred = (1 - knn_w) * pred + knn_w * knn
        a, b = pred - ctrl_mean, gt - ctrl_mean
        if np.std(a) > 1e-9 and np.std(b) > 1e-9:
            scores.append(pearsonr(a, b)[0])
    return float(np.mean(scores)) if scores else np.nan


rows = []
for rep in range(args.repeats):
    rng = np.random.RandomState(100 + rep)
    perm = rng.permutation(len(measured_all))
    n_held = max(1, int(len(measured_all) * args.frac))
    held = set(measured_all[perm[:n_held]].tolist())
    keep = set(measured_all[perm[n_held:]].tolist())
    bank, valid = build_bank(keep)
    for alpha, k, knn_k, knn_w in itertools.product([0.2, 0.35, 0.5], [10, 20],
                                                    [8, 15], [0.0, 0.5, 0.85]):
        s = evaluate(bank, valid, held, alpha, k, knn_k, knn_w, 1.0)
        rows.append(dict(rep=rep, alpha=alpha, k=k, knn_k=knn_k, knn_w=knn_w, pseudo_0seen=s))
    print(f'rep{rep} 完成', flush=True)

df = pd.DataFrame(rows)
out = os.path.join(ROOT, 'results', f'hyperparam_tuning_{args.dataset}_seed{args.seed}.csv')
df.to_csv(out, index=False)
g = df.groupby(['alpha', 'k', 'knn_k', 'knn_w']).pseudo_0seen.agg(['mean', 'std']).sort_values('mean', ascending=False)
print(f'\n伪验证（留出 {args.frac:.0%} 已测基因, {args.repeats} 次重复）Top-10:')
print(g.head(10).to_string())
print(f'\n保存: {out}')

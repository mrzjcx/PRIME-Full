"""审计 5: 用完全相同的命令/配置能否复现已存的 v31 预测 CSV？
   同时测试: GO 描述符的选取是否影响结果（缓存文件 glob 首个命中 = 不确定输入）
"""
import os, sys, glob, warnings, numpy as np, torch, h5py, pandas as pd
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

seed = 0; alpha = 0.5; K = 20; KK = 15; W = 0.85
ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_{seed}.h5ad', seed=seed, device='cpu')
N, No = ds.n_genes, ds.n_hvg
ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
_, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.).astype(np.float32); measured = np.where(has_single)[0]

X = np.zeros((N, 64), np.float32)
with h5py.File('ref-code/SLIM/data/gene_string_embeddings.v0.3.h5') as f:
    for i, g in enumerate(ds.ext_gene_names):
        if g in f: X[i] = np.asarray(f[g][:], dtype=np.float32)

gb_files = sorted(glob.glob('graphs/gobip_*.pt'))
cands = []
for c in gb_files:
    o = torch.load(c)
    if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == N:
        cands.append(c)
print('候选 GO 缓存文件（都满足 shape 判定）:', [os.path.basename(x) for x in cands], flush=True)

for c in sorted(glob.glob('graphs/ppi_*.pt')):
    if f'_{N}_' in os.path.basename(c): pei, pew = torch.load(c); break
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
r_ = np.concatenate([pei[0].numpy(), pei[1].numpy()]); c_ = np.concatenate([pei[1].numpy(), pei[0].numpy()])
v_ = np.concatenate([pew.numpy(), pew.numpy()])
A = coo_matrix((v_, (r_, c_)), shape=(N, N)).tocsr(); deg = np.asarray(A.sum(1)).ravel() + 1e-9
Dm = 1 / np.sqrt(deg); An = coo_matrix((v_ * Dm[r_] * Dm[c_], (r_, c_)), shape=(N, N)).tocsr()
lam, V = eigsh(An, k=32, which='LM')
Xbase = np.concatenate([X, (V * lam).astype(np.float32)], 1)
m_ctrl = ds.split_mask('train') & ds.control
Xc = ds.adata.X[m_ctrl]
st = np.stack([Xc.mean(0), Xc.std(0), (Xc > 0).mean(0)], 1)[:ds.n_hvg]
stf = np.zeros((N, 3), np.float32); stf[:ds.n_hvg] = st
Xbase = np.concatenate([Xbase, stf], 1)

nbrs = {}
for s_, d_, w_ in zip(pei[0].tolist(), pei[1].tolist(), pew.tolist()): nbrs.setdefault(s_, []).append((d_, w_))
template = ds.pert_centroid('train') - ctrl

def predict(nbrs, gon, X):
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xm = Xs[measured]; Ym = bank[measured] - template[None, :]
    Wm = np.linalg.solve(Xm.T @ Xm + np.eye(Xm.shape[1], dtype=np.float32), Xm.T @ Ym)
    ridge = Xs @ Wm + template[None, :]
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9); Xm_n = Xn[measured]
    mset = set(measured.tolist())
    def merged(g):
        sw = {}
        for v, w in nbrs.get(g, []): sw[v] = sw.get(v, 0.) + alpha * w
        for v, w in gon.get(g, []): sw[v] = sw.get(v, 0.) + (1 - alpha) * w
        return sorted(sw.items(), key=lambda x: -x[1])
    dh = np.zeros((N, No), np.float32)
    for g in range(N):
        if g in mset: dh[g] = bank[g]; continue
        lst = [(v, w) for v, w in merged(g) if v in mset][:K]
        if lst:
            ws = np.array([w for _, w in lst], np.float32); bs = np.stack([bank[v] for v, _ in lst])
            base = (bs * ws[:, None]).sum(0) / ws.sum()
            gate = min(1.0, sum(1 for v, _ in merged(g) if v in mset) / 1.0)
        else:
            base = ridge[g]; gate = 0.0
        pred = gate * base + (1 - gate) * ridge[g]
        sm = Xm_n @ Xn[g]; tp = np.argsort(-sm)[:KK]; w = np.clip(sm[tp], 0, None) ** 3
        knn = (bank[measured[tp]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        dh[g] = (1 - W) * pred + W * knn
    tr, te = ds.split_mask('train'), ds.split_mask('test')
    trc = set(np.unique(ds.conditions[tr]).tolist())
    ZC = [c for c in np.unique(ds.conditions[te]) if len([g for g in c.split('+') if g != 'ctrl']) == 2
          and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
    # combo residual interaction term (as in response_transfer.py)
    m_tr = ds.split_mask('train') & (~ds.control); resid = {}
    for c in np.unique(ds.conditions[m_tr]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2: continue
        gi = [ds.gene2idx[g] for g in gs]
        if not all(has_single[g] for g in gi): continue
        cm = m_tr & (ds.conditions == c)
        if cm.sum() < 5: continue
        resid[(min(gi), max(gi))] = (ds.adata.X[cm].mean(0) - ctrl) - bank[gi[0]] - bank[gi[1]]
    rs = []
    for c in ZC:
        gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        d_hat = dh[gs].sum(0)
        an = ad = 0.0
        for i, wi in merged(gs[0])[:K]:
            for j, wj in merged(gs[1])[:K]:
                key = (min(i, j), max(i, j))
                if key in resid:
                    w = wi * wj; an += w * resid[key]; ad += w
        if ad > 0: d_hat = d_hat + an / ad
        P = ctrl + d_hat; m = te & (ds.conditions == c); G = ds.adata.X[m].mean(0)
        rs.append(pearsonr(P - pert, G - pert)[0])
    return float(np.mean(rs)), ZC

stored = pd.read_csv(f'results/Norman2019_{seed}_v31_post-pred.csv')
cols = [c for c in stored.columns if c not in ('condition', 'n_train')]
trc_all = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
te = ds.split_mask('test')
zc_stored = [c for c in stored['condition']
             if len([g for g in c.split('+') if g != 'ctrl']) == 2
             and not any(f'{g}+ctrl' in trc_all or f'ctrl+{g}' in trc_all
                         for g in c.split('+') if g != 'ctrl')]
rs = []
for c in zc_stored:
    i = list(stored['condition']).index(c)
    G = ds.adata.X[te & (ds.conditions == c)].mean(0)
    rs.append(pearsonr(stored[cols].values[i] - pert, G - pert)[0])
print(f'\n已存 v31 CSV 的 0-seen (n={len(rs)}) = {np.mean(rs):.4f}', flush=True)

for c in cands:
    o = torch.load(c); mem = o[2].float().numpy()
    U, S, _ = np.linalg.svd(mem - mem.mean(0, keepdims=True), full_matrices=False)
    Xg = np.concatenate([Xbase, (U[:, :32] * S[:32]).astype(np.float32)], 1)
    sim = torch.zeros(0)
    mf = torch.as_tensor(mem); inter = mf @ mf.t(); rsum = mf.sum(1, keepdim=True)
    un = rsum + rsum.t() - inter
    S2 = torch.where(un > 0, inter / un.clamp(min=1e-9), torch.zeros_like(inter)); S2.fill_diagonal_(0)
    idx = torch.argsort(S2, 1, descending=True)[:, :20]; val = torch.gather(S2, 1, idx)
    gon = {i: [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02] for i in range(N)}
    s, _ = predict(nbrs, gon, Xg)
    print(f'  GO 缓存={os.path.basename(c):55s} → 复现 0-seen = {s:.4f}', flush=True)

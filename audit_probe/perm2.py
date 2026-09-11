"""审计 2: 检索通路特异性的严格对照。
A) 库内容置换（多随机种子）：若增益来自"已测响应内容"→应大幅掉分
B) 全局均值库（每基因同一个 Δ）：零知识基线
C) 库抽样 1/K（只保留 1/K 已测基因）：若特异 → 掉分应显著且单调
D) 邻居置换：若增益来自图结构特异 → 库不变只换邻居应掉分
"""
import os, sys, glob, warnings, numpy as np, torch, h5py
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
N, No = ds.n_genes, ds.n_hvg
_, valid, delta = ds.single_gene_stats(k_sparse=100)
BANK = np.nan_to_num(delta, nan=0.).astype(np.float32); MEAS = np.where(valid)[0]
ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
tr, te = ds.split_mask('train'), ds.split_mask('test')
trc = set(np.unique(ds.conditions[tr]).tolist())
ZC = []
for c in np.unique(ds.conditions[te]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) == 2 and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in gs): ZC.append(c)
print(f'0-seen={len(ZC)}, bank genes={len(MEAS)}', flush=True)

X = np.zeros((N, 64), np.float32)
with h5py.File('ref-code/SLIM/data/gene_string_embeddings.v0.3.h5') as f:
    for i, g in enumerate(ds.ext_gene_names):
        if g in f: X[i] = np.asarray(f[g][:], dtype=np.float32)
mem = None
for c in sorted(glob.glob('graphs/gobip_*.pt')):
    o = torch.load(c)
    if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == N: mem = o[2].float().numpy(); break
U, S, _ = np.linalg.svd(mem - mem.mean(0, keepdims=True), full_matrices=False)
X = np.concatenate([X, (U[:, :32] * S[:32]).astype(np.float32)], 1)
for c in sorted(glob.glob('graphs/ppi_*.pt')):
    if f'_{N}_' in os.path.basename(c): pei, pew = torch.load(c); break
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
r_ = np.concatenate([pei[0].numpy(), pei[1].numpy()]); c_ = np.concatenate([pei[1].numpy(), pei[0].numpy()])
v_ = np.concatenate([pew.numpy(), pew.numpy()])
A = coo_matrix((v_, (r_, c_)), shape=(N, N)).tocsr(); deg = np.asarray(A.sum(1)).ravel() + 1e-9
Dm = 1 / np.sqrt(deg); An = coo_matrix((v_ * Dm[r_] * Dm[c_], (r_, c_)), shape=(N, N)).tocsr()
lam, V = eigsh(An, k=32, which='LM'); X = np.concatenate([X, (V * lam).astype(np.float32)], 1)
Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
nbrs = {}
for s_, d_, w_ in zip(pei[0].tolist(), pei[1].tolist(), pew.tolist()): nbrs.setdefault(s_, []).append((d_, w_))
gon = {}
mf = torch.as_tensor(mem); inter = mf @ mf.t(); rs = mf.sum(1, keepdim=True); un = rs + rs.t() - inter
sim = torch.where(un > 0, inter / un.clamp(min=1e-9), torch.zeros_like(inter)); sim.fill_diagonal_(0)
idx = torch.argsort(sim, 1, descending=True)[:, :20]; val = torch.gather(sim, 1, idx)
for i in range(N): gon[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02]

def merged(g, nb=None, gn=None):
    nb = nbrs if nb is None else nb; gn = gon if gn is None else gn
    sw = {}
    for v, w in nb.get(g, []): sw[v] = sw.get(v, 0.) + 0.5 * w
    for v, w in gn.get(g, []): sw[v] = sw.get(v, 0.) + 0.5 * w
    return sorted(sw.items(), key=lambda x: -x[1])

def predict(bank, meas, nb=None, gn=None, Xn_=None, use_base=True, use_knn=True):
    Xn_ = Xn if Xn_ is None else Xn_
    mset = set(meas.tolist()); dh = np.zeros((N, No), np.float32)
    for g in range(N):
        if g in mset: dh[g] = bank[g]; continue
        if use_base:
            lst = [(v, w) for v, w in merged(g, nb, gn) if v in mset][:20]
            base = (np.stack([bank[v] for v, _ in lst]) * np.array([w for _, w in lst], np.float32)[:, None]).sum(0) / sum(w for _, w in lst) if lst else np.zeros(No, np.float32)
        else: base = np.zeros(No, np.float32)
        if use_knn:
            sm = Xn_[meas] @ Xn_[g]; tp = np.argsort(-sm)[:15]; w = np.clip(sm[tp], 0, None) ** 3
            knn = (bank[meas[tp]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        else: knn = np.zeros(No, np.float32)
        dh[g] = 0.15 * base + 0.85 * knn
    return dh

def score(dh):
    rs = []
    for c in ZC:
        gi = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        P = ctrl + dh[gi].sum(0); m = te & (ds.conditions == c); G = ds.adata.X[m].mean(0)
        rs.append(pearsonr(P - pert, G - pert)[0])
    return float(np.mean(rs))

print(f'[real]                      {score(predict(BANK, MEAS)):.4f}', flush=True)
print(f'[global-mean bank]          {score(predict(np.repeat(BANK[MEAS].mean(0)[None], N, 0), MEAS)):.4f}', flush=True)
s_all = []
for rs_ in [11, 22, 33]:
    rng = np.random.RandomState(rs_); p = rng.permutation(len(MEAS)); b = BANK.copy(); b[MEAS] = BANK[MEAS[p]]
    s_all.append(score(predict(b, MEAS)))
print(f'[shuffle bank x3]           {np.mean(s_all):.4f}  (each {[round(x,4) for x in s_all]})', flush=True)
s_all = []
for rs_ in [11, 22, 33]:
    rng = np.random.RandomState(rs_); P = rng.permutation(N)
    nb2 = {int(P[s_]): [(int(P[d_]), w_) for d_, w_ in lst] for s_, lst in nbrs.items()}
    Xn2 = np.zeros_like(Xn); Xn2[P] = Xn
    s_all.append(score(predict(BANK, MEAS, nb=nb2, Xn_=Xn2)))
print(f'[shuffle neighbors x3]      {np.mean(s_all):.4f}  (each {[round(x,4) for x in s_all]})', flush=True)
for frac in [0.75, 0.5, 0.25]:
    ss = []
    for rs_ in [11, 22]:
        rng = np.random.RandomState(rs_); keep = rng.choice(MEAS, int(len(MEAS) * frac), replace=False)
        ss.append(score(predict(BANK, keep)))
    print(f'[shard bank {frac:.0%} x2]        {np.mean(ss):.4f}', flush=True)
# component-only
print(f'[kNN only (no graph)]       {score(predict(BANK, MEAS, use_base=False)):.4f}', flush=True)
print(f'[graph only (no kNN)]       {score(predict(BANK, MEAS, use_knn=False)):.4f}', flush=True)
print(f'[shuffle neighbors, kNN only]{score(predict(BANK, MEAS, nb={int(p):[(int(q),w) for q,w in l] for p,l in nbrs.items()}, use_base=False)):.4f}', flush=True)

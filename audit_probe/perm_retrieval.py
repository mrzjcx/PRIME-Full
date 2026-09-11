"""审计脚本（临时）: 检索通路 v31 的置换检验 —— 检验 0-seen 增益是否真的来自先验图+已测响应库。

mode: real / shuffle_bank(库内容对调) / shuffle_graph(基因标签置换) / global_mean(零知识基线)
"""
import os, sys, glob, warnings, argparse, numpy as np, torch, h5py
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--modes', nargs='+', default=['real', 'shuffle_bank', 'shuffle_graph', 'global_mean'])
args = ap.parse_args()

def build(seed):
    ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_{seed}.h5ad', seed=seed, device='cpu')
    N, No = ds.n_genes, ds.n_hvg
    _, valid, delta = ds.single_gene_stats(k_sparse=100)
    bank = np.nan_to_num(delta, nan=0.).astype(np.float32)
    meas = np.where(valid)[0]
    X = np.zeros((N, 64), np.float32)
    with h5py.File(os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')) as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f: X[i] = np.asarray(f[g][:], dtype=np.float32)
    mem = None
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
        o = torch.load(c)
        if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == N:
            mem = o[2].float().numpy(); break
    if mem is not None:
        U, S, _ = np.linalg.svd(mem - mem.mean(0, keepdims=True), full_matrices=False)
        X = np.concatenate([X, (U[:, :32] * S[:32]).astype(np.float32)], 1)
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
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
    for s_, d_, w_ in zip(pei[0].tolist(), pei[1].tolist(), pew.tolist()):
        nbrs.setdefault(s_, []).append((d_, w_))
    gon = {}
    if mem is not None:
        mf = torch.as_tensor(mem); inter = mf @ mf.t(); rs = mf.sum(1, keepdim=True)
        un = rs + rs.t() - inter
        sim = torch.where(un > 0, inter / un.clamp(min=1e-9), torch.zeros_like(inter)); sim.fill_diagonal_(0)
        idx = torch.argsort(sim, 1, descending=True)[:, :20]; val = torch.gather(sim, 1, idx)
        for i in range(N):
            gon[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02]
    return ds, N, No, bank, meas, Xn, nbrs, gon

def predict(ds, N, No, bank, meas, Xn, nbrs, gon, mode):
    rng = np.random.RandomState(777)
    if mode == 'shuffle_bank':
        perm = rng.permutation(len(meas)); bank = bank.copy(); bank[meas] = bank[meas[perm]]
    if mode == 'shuffle_graph':
        P = rng.permutation(N)
        nbrs = {int(P[s_]): [(int(P[d_]), w_) for d_, w_ in lst] for s_, lst in nbrs.items()}
        Xn2 = np.zeros_like(Xn); Xn2[P] = Xn; Xn = Xn2
    def merged(g):
        sw = {}
        for v, w in nbrs.get(g, []): sw[v] = sw.get(v, 0.) + 0.5 * w
        for v, w in gon.get(g, []): sw[v] = sw.get(v, 0.) + 0.5 * w
        return sorted(sw.items(), key=lambda x: -x[1])
    mset = set(meas.tolist()); dh = np.zeros((N, No), np.float32)
    for g in range(N):
        if g in mset:
            dh[g] = bank[g]; continue
        if mode == 'global_mean':
            dh[g] = bank[meas].mean(0); continue
        lst = [(v, w) for v, w in merged(g) if v in mset][:20]
        if lst:
            ws = np.array([w for _, w in lst], np.float32); bs = np.stack([bank[v] for v, _ in lst])
            base = (bs * ws[:, None]).sum(0) / ws.sum()
        else:
            base = np.zeros(No, np.float32)
        sm = Xn[meas] @ Xn[g]; tp = np.argsort(-sm)[:15]
        w = np.clip(sm[tp], 0, None) ** 3
        knn = (bank[meas[tp]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        dh[g] = 0.15 * base + 0.85 * knn
    return dh

ds, N, No, bank, meas, Xn, nbrs, gon = build(args.seed)
ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
tr = ds.split_mask('train'); te = ds.split_mask('test')
trc = set(np.unique(ds.conditions[tr]).tolist())
zc = []
for c in np.unique(ds.conditions[te]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) == 2 and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in gs): zc.append(c)
print(f'seed{args.seed}: 0-seen 条件 {len(zc)} 条, 库内已测基因 {len(meas)} 个', flush=True)
for mode in args.modes:
    dh = predict(ds, N, No, bank, meas, Xn, nbrs, gon, mode)
    rs = []
    for c in zc:
        gi = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        P = ctrl + dh[gi].sum(0); m = te & (ds.conditions == c); G = ds.adata.X[m].mean(0)
        rs.append(pearsonr(P - pert, G - pert)[0])
    print(f'  mode={mode:14s} 0-seen corr_all_allpert = {np.mean(rs):.4f}', flush=True)

"""剪枝实验 v2: 严格留出基因 + 正确的相关口径 + 复杂度阶梯

修正: 评估用**逐基因 Pearson**（pred Δ vs true Δ，Δ 以 ctrl 均值为参考），
      与论文 0-seen 口径同构（都是"一个响应向量 vs 另一个响应向量"），只是把
      "跨 42 条条件"换成"跨 34 个留出基因"，从而可以在训练集内部构造真 0-seen。

阶梯（每级只加一个组件，测增量）:
  L0 zero       Δ̂ = 0                        （= 用 ctrl 均值预测）
  L1 gmean      Δ̂ = mean(库内全部已测 Δ)      （零参数、零先验）
  L2 combo_mean L1 + 训练集组合残差全局均值
  L3 ridge      描述符 Ridge（STRING64+GO32+PPI谱32+ctrl统计3，去模板目标）
  L4 +knn       L3 ⊕ 嵌入 kNN（top-15, cos³）
  L5 +graph     L4 ⊕ 图邻居检索（STRING+GO, α=0.5, top-20, 门控）
  L6 graph_only 仅图邻居检索（无 Ridge/kNN，用于确认图通道是否独立有用）

用法: python3 audit_probe/prune_ladder.py --seeds 0 1 2 --frac 0.5 --repeats 5
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, wilcoxon

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import h5py
from prime.config import DATA_DIR
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--frac', type=float, default=0.5)
ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--alpha', type=float, default=0.5)
ap.add_argument('--k', type=int, default=20)
ap.add_argument('--knn-k', type=int, default=15)
ap.add_argument('--knn-w', type=float, default=0.85)
ap.add_argument('--gate-k', type=float, default=1.0)
ap.add_argument('--out', default='results/prune_ladder')
args = ap.parse_args()


def resources(seed):
    ds = PertDataset(os.path.join(DATA_DIR, 'norman2019', f'norman2019_{seed}.h5ad'),
                     seed=seed, device='cpu')
    N, No = ds.n_genes, ds.n_hvg
    ctrl, pert = ds.ctrl_mean('train'), ds.pert_centroid('train')
    X = np.zeros((N, 64), np.float32)
    with h5py.File(os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')) as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                X[i] = np.asarray(f[g][:], dtype=np.float32)
    mem = None
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
        o = torch.load(c)
        if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == N:
            mem = o[2].float().numpy()
            break
    if mem is not None:
        U, S, _ = np.linalg.svd(mem - mem.mean(0, keepdims=True), full_matrices=False)
        X = np.concatenate([X, (U[:, :32] * S[:32]).astype(np.float32)], 1)
    for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
        if f'_{N}_' in os.path.basename(c):
            pei, pew = torch.load(c)
            break
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh
    r_ = np.concatenate([pei[0].numpy(), pei[1].numpy()])
    c_ = np.concatenate([pei[1].numpy(), pei[0].numpy()])
    v_ = np.concatenate([pew.numpy(), pew.numpy()])
    A = coo_matrix((v_, (r_, c_)), shape=(N, N)).tocsr()
    dg = np.asarray(A.sum(1)).ravel() + 1e-9
    Dm = 1.0 / np.sqrt(dg)
    An = coo_matrix((v_ * Dm[r_] * Dm[c_], (r_, c_)), shape=(N, N)).tocsr()
    lam, V = eigsh(An, k=32, which='LM')
    X = np.concatenate([X, (V * lam).astype(np.float32)], 1)
    mc = ds.split_mask('train') & ds.control
    Xc = ds.adata.X[mc]
    st = np.stack([Xc.mean(0), Xc.std(0), (Xc > 0).mean(0)], 1)[:No]
    stf = np.zeros((N, 3), np.float32)
    stf[:No] = st
    X = np.concatenate([X, stf], 1)
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
    nbrs = {}
    for s_, d_, w_ in zip(pei[0].tolist(), pei[1].tolist(), pew.tolist()):
        nbrs.setdefault(s_, []).append((d_, w_))
    gon = {}
    if mem is not None:
        mf = torch.as_tensor(mem)
        inter = mf @ mf.t()
        rs = mf.sum(1, keepdim=True)
        un = rs + rs.t() - inter
        sm = torch.where(un > 0, inter / un.clamp(min=1e-9), torch.zeros_like(inter))
        sm.fill_diagonal_(0)
        ix = torch.argsort(sm, 1, descending=True)[:, :20]
        vl = torch.gather(sm, 1, ix)
        for i in range(N):
            gon[i] = [(int(ix[i, j]), float(vl[i, j])) for j in range(20) if vl[i, j] > 0.02]
    return dict(ds=ds, N=N, No=No, ctrl=ctrl, pert=pert, Xs=Xs, Xn=Xn, nbrs=nbrs, gon=gon)


def bank_from(ds, keep):
    N, No = ds.n_genes, ds.n_hvg
    ctrl = ds.ctrl_mean('train')
    m = ds.split_mask('train') & (~ds.control)
    acc = np.zeros((N, No))
    w = np.zeros(N)
    for cond in np.unique(ds.conditions[m]):
        gs = [g for g in cond.split('+') if g != 'ctrl']
        if len(gs) != 1:
            continue
        gi = ds.gene2idx[gs[0]]
        if gi not in keep:
            continue
        cm = m & (ds.conditions == cond)
        n = int(cm.sum())
        if n < 5:
            continue
        acc[gi] += (ds.adata.X[cm].mean(0) - ctrl) * n
        w[gi] += n
    val = w > 0
    b = np.zeros((N, No), np.float32)
    b[val] = (acc[val] / w[val, None]).astype(np.float32)
    return b, val


def truth(ds, gi):
    m = ds.split_mask('train') & (~ds.control)
    ctrl = ds.ctrl_mean('train')
    for cond in np.unique(ds.conditions[m]):
        gs = [g for g in cond.split('+') if g != 'ctrl']
        if len(gs) == 1 and ds.gene2idx[gs[0]] == gi:
            cm = m & (ds.conditions == cond)
            if cm.sum() >= 5:
                return ds.adata.X[cm].mean(0) - ctrl
    return None


def ladder(R, bank, val, tids):
    ds, N, No = R['ds'], R['N'], R['No']
    Xs, Xn, nbrs, gon = R['Xs'], R['Xn'], R['nbrs'], R['gon']
    meas = np.where(val)[0]
    mset = set(meas.tolist())
    res = {}
    gmean = bank[meas].mean(0)
    res['L0_zero'] = np.zeros((len(tids), No), np.float32)
    res['L1_gmean'] = np.repeat(gmean[None], len(tids), 0).copy()
    tmpl = R['pert'] - R['ctrl']
    Xm, Ym = Xs[meas], bank[meas] - tmpl[None, :]
    W = np.linalg.solve(Xm.T @ Xm + np.eye(Xm.shape[1], dtype=np.float32), Xm.T @ Ym)
    ridge = Xs @ W + tmpl[None, :]
    Xmn = Xn[meas]
    L2, L3, L4, L5, L6 = [], [], [], [], []
    for g in tids:
        sm = Xmn @ Xn[g]
        tp = np.argsort(-sm)[:args.knn_k]
        w = np.clip(sm[tp], 0, None) ** 3
        knn = (bank[meas[tp]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        lst = [(v, ww) for v, ww in sorted(
            {**{v: args.alpha * ww for v, ww in nbrs.get(g, [])},
             **{v: (1 - args.alpha) * ww for v, ww in gon.get(g, [])}}.items(),
            key=lambda x: -x[1]) if v in mset][:args.k]
        nnb = sum(1 for v, _ in sorted(
            {**{v: args.alpha * ww for v, ww in nbrs.get(g, [])},
             **{v: (1 - args.alpha) * ww for v, ww in gon.get(g, [])}}.items(),
            key=lambda x: -x[1]) if v in mset)
        if lst:
            ws = np.array([x[1] for x in lst], np.float32)
            ret = (np.stack([bank[v] for v, _ in lst]) * ws[:, None]).sum(0) / ws.sum()
            gate = min(1.0, nnb / max(args.gate_k, 1e-6))
            base = gate * ret + (1 - gate) * ridge[g]
        else:
            base = ridge[g]
        L6.append(base)
        L3.append(ridge[g])
        L2.append(gmean)
        L4.append((1 - args.knn_w) * ridge[g] + args.knn_w * knn)
        L5.append((1 - args.knn_w) * base + args.knn_w * knn)
    res['L2_combo_mean'] = np.stack(L2)
    res['L3_ridge'] = np.stack(L3)
    res['L4_ridge_knn'] = np.stack(L4)
    res['L5_full'] = np.stack(L5)
    res['L6_graph_only'] = np.stack(L6)
    return res


rows = []
for seed in args.seeds:
    R = resources(seed)
    ds = R['ds']
    _, hs, _ = ds.single_gene_stats(k_sparse=100)
    allm = np.where(hs)[0]
    for rep in range(args.repeats):
        rng = np.random.RandomState(1000 + rep)
        p = rng.permutation(len(allm))
        nh = max(1, int(len(allm) * args.frac))
        held = allm[p[:nh]]
        keep = set(allm[p[nh:]].tolist())
        bank, val = bank_from(ds, keep)
        tids = [g for g in held if truth(ds, g) is not None]
        gt = np.stack([truth(ds, g) for g in tids])
        lv = ladder(R, bank, val, tids)
        for name, P in lv.items():
            for i, g in enumerate(tids):
                a, b = P[i] - R['ctrl'], gt[i]
                r = pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
                rows.append(dict(seed=seed, rep=rep, gene=int(g), level=name, r=r))
    print(f'seed{seed} done', flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, args.out + '.csv'), index=False)
print(f'\n===== 留出基因（每 rep {nh} 个, 共 {len(tids)} 个/rep）逐基因相关 =====')
piv = df.pivot_table(index='level', columns='seed', values='r', aggfunc='mean')
piv['mean'] = piv.mean(1)
print(piv.round(4).to_string())
print('\n===== 逐级增量（相对上一级, 配对 Wilcoxon over 基因×rep）=====')
order = ['L0_zero', 'L1_gmean', 'L2_combo_mean', 'L3_ridge', 'L4_ridge_knn', 'L5_full', 'L6_graph_only']
for prev, cur in zip(order, order[1:]):
    a = df[df.level == prev].sort_values(['seed', 'rep', 'gene']).r.values
    b = df[df.level == cur].sort_values(['seed', 'rep', 'gene']).r.values
    if len(a) != len(b):
        continue
    try:
        _, pval = wilcoxon(b, a)
    except Exception:
        pval = np.nan
    print(f'  {prev:14s} → {cur:14s}  Δ={b.mean()-a.mean():+.4f}  p={pval:.2e}')
print(f'\n保存: {args.out}.csv')

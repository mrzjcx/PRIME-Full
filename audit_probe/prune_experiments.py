"""剪枝用诊断实验（只读，不修改任何主线代码）。

目标: 回答"检索通路为什么在未见基因上得分高"，并给出各组件对 0-seen 的**真实**贡献。

实验设计
  E1 严格留出基因协议（held-out gene）:
      在训练集已测基因内部随机留出 50% 作为"评估基因"，只用剩下 50% 构建检索库。
      评估集 = 留出基因的**单基因**响应（库中完全没有该基因的测量）。
      这与"0-seen 组合"不同: 后者两个基因在整个数据集中都有高质量单基因测量，
      只是被 split 分到了别处；E1 更接近真实的"从未测过的新基因"。
      → 若 E1 增益远小于 0-seen 组合的增益，说明 0-seen 高分来自"基因其实被表征过"。

  E2 复杂度阶梯（同一评估集上逐级加组件）:
      L0 zero  : Δ̂ = 0（等价于用 ctrl 均值预测）
      L1 gmean : Δ̂ = mean(库内所有 Δ)            —— 零参数、零先验，复杂度 O(1)
      L2 gmean+int : + 训练集组合残差的全局均值
      L3 ridge : 描述符 Ridge（131 维 → 5045 维）
      L4 +knn  : 嵌入 kNN 响应迁移（top-15, cos³ 加权）
      L5 +graph: 图邻居检索（STRING+GO, α=0.5, top-20）
      → 报告每一级增量，找出"有用的部分"。

用法: python3 audit_probe/prune_experiments.py --seeds 0 1 2 --frac 0.5 --repeats 3
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import h5py
from scipy.stats import pearsonr

from prime.config import DATA_DIR
from prime.data.dataset import PertDataset

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='norman2019')
ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--frac', type=float, default=0.5, help='留出基因比例')
ap.add_argument('--repeats', type=int, default=3)
ap.add_argument('--alpha', type=float, default=0.5)
ap.add_argument('--k', type=int, default=20)
ap.add_argument('--knn-k', type=int, default=15)
ap.add_argument('--knn-w', type=float, default=0.85)
ap.add_argument('--gate-k', type=float, default=1.0)
ap.add_argument('--out', default='results/prune_diagnostics.csv')
args = ap.parse_args()

DISPLAY = {'norman2019': ('norman2019', 'Norman2019')}
subdir, display = DISPLAY[args.dataset]


def load_resources(seed):
    """一次性加载: 数据集 / 描述符(STRING64+GO32+PPI谱32+ctrl统计3) / 邻居表。"""
    ds = PertDataset(os.path.join(DATA_DIR, subdir, f'{args.dataset}_{seed}.h5ad'),
                     seed=seed, device='cpu')
    N, No = ds.n_genes, ds.n_hvg
    ctrl_mean = ds.ctrl_mean('train')
    pert_mean = ds.pert_centroid('train')
    # 描述符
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
            ppi_ei, ppi_ew = torch.load(c)
            break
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
    X = np.concatenate([X, (V * lam).astype(np.float32)], 1)
    m_ctrl = ds.split_mask('train') & ds.control
    Xc = ds.adata.X[m_ctrl]
    st = np.stack([Xc.mean(0), Xc.std(0), (Xc > 0).mean(0)], 1)[:ds.n_hvg]
    stf = np.zeros((N, 3), np.float32)
    stf[:ds.n_hvg] = st
    X = np.concatenate([X, stf], 1)
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
    nbrs = {}
    for s_, d_, w_ in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
        nbrs.setdefault(s_, []).append((d_, w_))
    gon = {}
    if mem is not None:
        mf = torch.as_tensor(mem)
        inter = mf @ mf.t()
        rs = mf.sum(1, keepdim=True)
        un = rs + rs.t() - inter
        sim = torch.where(un > 0, inter / un.clamp(min=1e-9), torch.zeros_like(inter))
        sim.fill_diagonal_(0)
        idx = torch.argsort(sim, 1, descending=True)[:, :20]
        val = torch.gather(sim, 1, idx)
        for i in range(N):
            gon[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02]
    return dict(ds=ds, N=N, No=No, ctrl_mean=ctrl_mean, pert_mean=pert_mean,
                Xs=Xs, Xn=Xn, nbrs=nbrs, gon=gon)


def train_single_deltas(ds, keep_ids):
    """只用 keep_ids 中的基因条件构建单基因响应库（细胞数加权）。"""
    N, No = ds.n_genes, ds.n_hvg
    ctrl_mean = ds.ctrl_mean('train')
    m_tr = ds.split_mask('train') & (~ds.control)
    acc = np.zeros((N, No))
    wsum = np.zeros(N)
    for cond in np.unique(ds.conditions[m_tr]):
        gs = [g for g in cond.split('+') if g != 'ctrl']
        if len(gs) != 1:
            continue
        gi = ds.gene2idx[gs[0]]
        if gi not in keep_ids:
            continue
        cm = m_tr & (ds.conditions == cond)
        n = int(cm.sum())
        if n < 5:
            continue
        acc[gi] += (ds.adata.X[cm].mean(axis=0) - ctrl_mean) * n
        wsum[gi] += n
    valid = wsum > 0
    bank = np.zeros((N, No), np.float32)
    bank[valid] = (acc[valid] / wsum[valid, None]).astype(np.float32)
    return bank, valid


def truth_single(ds, gene_id):
    """某基因的单基因扰动真值响应（训练集内）。"""
    m_tr = ds.split_mask('train') & (~ds.control)
    ctrl_mean = ds.ctrl_mean('train')
    for cond in np.unique(ds.conditions[m_tr]):
        gs = [g for g in cond.split('+') if g != 'ctrl']
        if len(gs) == 1 and ds.gene2idx[gs[0]] == gene_id:
            cm = m_tr & (ds.conditions == cond)
            if cm.sum() >= 5:
                return ds.adata.X[cm].mean(axis=0) - ctrl_mean
    return None


def combo_residuals(ds, bank, valid):
    """训练集组合残差 Δ_ij - Δ_i - Δ_j（仅两基因都在库中的组合）。"""
    m_tr = ds.split_mask('train') & (~ds.control)
    ctrl_mean = ds.ctrl_mean('train')
    out = {}
    for cond in np.unique(ds.conditions[m_tr]):
        gs = [g for g in cond.split('+') if g != 'ctrl']
        if len(gs) != 2:
            continue
        gi = [ds.gene2idx[g] for g in gs]
        if not all(valid[g] for g in gi):
            continue
        cm = m_tr & (ds.conditions == cond)
        if cm.sum() < 5:
            continue
        out[(min(gi), max(gi))] = (ds.adata.X[cm].mean(axis=0) - ctrl_mean) - bank[gi[0]] - bank[gi[1]]
    return out


def predict_levels(R, bank, valid, resid, target_ids):
    """按复杂度阶梯 L1..L5 预测 target_ids 的响应（每个基因一行）。"""
    ds, N, No = R['ds'], R['N'], R['No']
    Xs, Xn, nbrs, gon = R['Xs'], R['Xn'], R['nbrs'], R['gon']
    meas = np.where(valid)[0]
    mset = set(meas.tolist())
    out = {}
    # L1 全局均值
    gmean = bank[meas].mean(0)
    out['L1_gmean'] = np.repeat(gmean[None], len(target_ids), 0).copy()
    # L2 + 组合残差全局均值
    if resid:
        rmean = np.mean(np.stack(list(resid.values())), 0)
    else:
        rmean = np.zeros(No, np.float32)
    out['L2_gmean_int'] = out['L1_gmean'] + rmean[None, :]
    # L3 Ridge（去模板目标）
    template = R['pert_mean'] - R['ctrl_mean']
    Xm, Ym = Xs[meas], bank[meas] - template[None, :]
    W = np.linalg.solve(Xm.T @ Xm + np.eye(Xm.shape[1], dtype=np.float32), Xm.T @ Ym)
    ridge = Xs @ W + template[None, :]
    out['L3_ridge'] = np.stack([ridge[g] for g in target_ids])

    def merged(g):
        sw = {}
        for v, w in nbrs.get(g, []):
            sw[v] = sw.get(v, 0.) + args.alpha * w
        for v, w in gon.get(g, []):
            sw[v] = sw.get(v, 0.) + (1 - args.alpha) * w
        return sorted(sw.items(), key=lambda x: -x[1])

    Xm_n = Xn[meas]
    l4, l5 = [], []
    for g in target_ids:
        # L3 -> L4: + kNN
        sm = Xm_n @ Xn[g]
        tp = np.argsort(-sm)[:args.knn_k]
        w = np.clip(sm[tp], 0, None) ** 3
        knn = (bank[meas[tp]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        l4.append(ridge[g] * (1 - args.knn_w) + args.knn_w * knn)
        # L4 -> L5: + 图邻居检索（门控）
        lst = [(v, w) for v, w in merged(g) if v in mset][:args.k]
        n_nb = sum(1 for v, _ in merged(g) if v in mset)
        if lst:
            ws = np.array([w for _, w in lst], np.float32)
            bs = np.stack([bank[v] for v, _ in lst])
            ret = (bs * ws[:, None]).sum(0) / ws.sum()
            gate = min(1.0, n_nb / max(args.gate_k, 1e-6))
            base = gate * ret + (1 - gate) * ridge[g]
        else:
            base = ridge[g]
        l5.append(base * (1 - args.knn_w) + args.knn_w * knn)
    out['L4_ridge_knn'] = np.stack(l4)
    out['L5_full'] = np.stack(l5)
    return out


def main():
    rows = []
    for seed in args.seeds:
        R = load_resources(seed)
        ds, N = R['ds'], R['N']
        _, has_single, _ = ds.single_gene_stats(k_sparse=100)
        measured_all = np.where(has_single)[0]
        print(f'=== seed{seed}: 训练集已测基因 {len(measured_all)} ===', flush=True)
        for rep in range(args.repeats):
            rng = np.random.RandomState(1000 + rep)
            perm = rng.permutation(len(measured_all))
            n_hold = max(1, int(len(measured_all) * args.frac))
            held = measured_all[perm[:n_hold]]
            keep = set(measured_all[perm[n_hold:]].tolist())
            bank, valid = train_single_deltas(ds, keep)
            resid = combo_residuals(ds, bank, valid)
            levels = predict_levels(R, bank, valid, resid, held)
            # 真值
            gts, tids = [], []
            for g in held:
                t = truth_single(ds, g)
                if t is not None:
                    gts.append(t)
                    tids.append(g)
            if not gts:
                continue
            G = np.stack(gts)
            for name, P in levels.items():
                # 基因级响应相关（与 0-seen 条件的评估口径一致: 逐"条件"Pearson 后平均）
                rs = [pearsonr(P[i] - R['pert_mean'], G[i] - R['pert_mean'])[0]
                      for i in range(len(G))
                      if np.std(P[i]) > 1e-9 and np.std(G[i]) > 1e-9]
                rows.append(dict(seed=seed, rep=rep, level=name, n_genes=len(rs),
                                 mean_corr=float(np.mean(rs))))
                print(f'  rep{rep} {name:14s} n={len(rs):3d}  corr={np.mean(rs):+.4f}', flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    df.to_csv(os.path.join(ROOT, args.out), index=False)
    print('\n===== 复杂度阶梯汇总（留出基因, 3 seed × %d rep 平均）=====' % args.repeats)
    piv = df.pivot_table(index='level', columns='seed', values='mean_corr', aggfunc='mean')
    piv['mean'] = piv.mean(1)
    print(piv.round(4).to_string())
    print(f'\n保存: {args.out}')


if __name__ == '__main__':
    main()

"""检索过程追踪: 对指定 0-seen 条件，逐步打印检索通路做了什么。

用法: python3 analysis/trace_retrieval.py --seed 0 --condition MAP2K3+MAP2K6
"""
import argparse, os, sys, glob
import numpy as np
import torch
import h5py
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--condition', default='MAP2K3+MAP2K6')
ap.add_argument('--alpha', type=float, default=0.5)
ap.add_argument('--k', type=int, default=20)
ap.add_argument('--knn-w', type=float, default=0.85)
ap.add_argument('--top', type=int, default=8, help='展示前 N 个贡献邻居')
args = ap.parse_args()

ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{args.seed}.h5ad',
                 seed=args.seed, device='cpu')
N, No = ds.n_genes, ds.n_hvg
ctrl_mean = ds.ctrl_mean('train'); pert_mean = ds.pert_centroid('train')
m_tr = ds.split_mask('train') & (~ds.control)

# 1) 响应库
_, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
measured = np.where(has_single)[0]; meas_set = set(measured.tolist())
print(f'[步骤1] 响应库: {len(measured)} 个已测基因（来自训练集单基因条件，逐细胞数加权平均）')

# 2) 邻居
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'ppi_*.pt'))):
    if f'_{N}_' in os.path.basename(c):
        ppi_ei, ppi_ew = torch.load(c); break
nbrs = {}
for s_, d_, w_ in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
    nbrs.setdefault(s_, []).append((d_, w_))
go_nbrs = {}
for c in sorted(glob.glob(os.path.join(ROOT, 'graphs', 'gobip_*.pt'))):
    obj = torch.load(c)
    if isinstance(obj, tuple) and len(obj) == 3 and obj[2] is not None and obj[2].shape[0] == N:
        mem = obj[2].float(); break
inter = mem @ mem.t(); rs = mem.sum(1, keepdim=True)
union = rs + rs.t() - inter
sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
sim.fill_diagonal_(0)
idx = torch.argsort(sim, 1, descending=True)[:, :20]
val = torch.gather(sim, 1, idx)
for i in range(N):
    go_nbrs[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(20) if val[i, j] > 0.02]
print(f'[步骤2] 邻居表: STRING PPI + GO-Jaccard（各 top-20）已构建')

def merged(g):
    sw = {}
    for v, w in nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + args.alpha * w
    for v, w in go_nbrs.get(g, []):
        sw[v] = sw.get(v, 0.0) + (1 - args.alpha) * w
    return sorted(sw.items(), key=lambda x: -x[1])

# 3) 追踪条件
genes = [g for g in args.condition.split('+') if g != 'ctrl']
print(f'\n[步骤3] 追踪条件 {args.condition}（基因: {genes}）')
d_hat = np.zeros(No, np.float32)
for gname in genes:
    g = ds.gene2idx[gname]
    lst_all = merged(g)
    lst = [(v, w) for v, w in lst_all if v in meas_set][:args.k]
    print(f'\n  ── 基因 {gname} (index {g}) ──')
    print(f'     STRING 邻居 {len(nbrs.get(g, []))} 个, GO 邻居 {len(go_nbrs.get(g, []))} 个, '
          f'其中已测 {len([1 for v,_ in lst_all if v in meas_set])} 个')
    if not lst:
        print('     ⚠ 无已测邻居 → 使用 Ridge 描述符回退')
        continue
    ws = np.array([w for _, w in lst], np.float32)
    contrib = np.stack([bank[v] for v, _ in lst])
    est = (contrib * ws[:, None]).sum(0) / ws.sum()
    print(f'     取 top-{args.k} 已测邻居加权平均（权重总和 {ws.sum():.3f}）：')
    for v, w in lst[:args.top]:
        print(f'       {ds.ext_gene_names[v]:12s} 权重 {w:.3f} ({w/ws.sum()*100:5.1f}%)')
    print(f'     → 该基因的响应估计 ||Δ̂|| = {np.linalg.norm(est):.3f}')
    d_hat += est

print(f'\n[步骤4] 组合加性合成 Δ̂(g1+g2) = Σ Δ̂(gᵢ)，||Δ̂|| = {np.linalg.norm(d_hat):.3f}')
print('[步骤5] x̂ = μ_ctrl + Δ̂ （+ 与学习式通路按 0.7/0.2/0.1 融合）')

# 验证
m_te = ds.split_mask('test') & (ds.conditions == args.condition)
gt = ds.adata.X[m_te].mean(axis=0)
a, b = d_hat, gt - pert_mean
r = pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
print(f'\n[验证] 检索通路单独预测 vs 真值（O_pert 参考）: r = {r:.3f}')
import pandas as pd
try:
    v31 = pd.read_csv(os.path.join(ROOT, f'results/Norman2019_{args.seed}_v31_post-pred.csv'), index_col=0)
    v33 = pd.read_csv(os.path.join(ROOT, f'results/Norman2019_{args.seed}_v33_post-pred.csv'), index_col=0)
    ge = pd.read_csv(os.path.join(ROOT, f'results/Norman2019_{args.seed}_gears_post-pred.csv'), index_col=0)
    cols = [c for c in v33.columns if c != 'n_train']
    for name, d in [('v31 (检索通路)', v31), ('v33 (最终融合)', v33), ('GEARS', ge)]:
        p = d.loc[args.condition, cols].values.astype(float)
        aa, bb = p - pert_mean, gt - pert_mean
        print(f'         {name:16s}: r = {pearsonr(aa, bb)[0]:.3f}')
except Exception as e:
    print('        (读取预测 CSV 失败:', e, ')')

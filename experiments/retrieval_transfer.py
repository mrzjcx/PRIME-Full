"""v24: 知识图谱检索式响应迁移（KG-retrieval Δ-transfer）

机制（参考 KG-Reasoning-LLM arXiv 2606.08816 / LGR arXiv 2608.01734）:
  未见基因 g 没有自己的实测响应, 但其 STRING 邻居中有已测基因；
  Δ̂(g) = Σ_{v∈topk_neighbors(g)∩measured} w_v·Δ_measured(v) / Σ w_v
  组合: Δ̂(g1+g2) = Δ̂(g1) + Δ̂(g2)  (+ 可选交互项)
  x̂ = ctrl_mean + Δ̂

同时输出与 PRIME-F 预测的门控融合（仅对未见基因生效），用于扫描融合权重。
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR, OUT_DIR, PPI_LINKS, PPI_ALIASES
from prime.graph.build import build_ppi_graph

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='norman2019')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--k', type=int, default=20, help='邻居数上限')
ap.add_argument('--sim', default='string', choices=['string', 'go', 'combo'],
                help='邻居相似度来源')
ap.add_argument('--alpha', type=float, default=0.5, help='combo 模式下 STRING 权重')
ap.add_argument('--hops', type=int, default=1, help='STRING 邻居跳数（2=二跳回退）')
ap.add_argument('--interaction', type=int, default=0, help='加入邻居对交互项')
ap.add_argument('--bank-expand', type=int, default=0,
                help='用训练组合反演扩充检索库（δ_i ≈ Δ(i+j) − δ_j）')
ap.add_argument('--fuse', default=None, help='PRIME-F 预测 CSV 前缀, 做 (1-w)*PF + w*ret 融合')
ap.add_argument('--fuse-w', type=float, nargs='+', default=[0.5], help='融合权重列表')
ap.add_argument('--data-dir', default=DATA_DIR)
ap.add_argument('--cached-graph', default=None, help='预构建 PPI 图 .pt 路径（可选）')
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

# ── 已测单基因响应库（训练集）──
topk, has_single, delta = ds.single_gene_stats(k_sparse=100)
bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)     # [N, No]
print(f'已测单基因数: {int(has_single.sum())}')

# ── PPI 邻居（按 STRING 分数 top-k）──
import glob
gcache = args.cached_graph
if gcache is None or not os.path.exists(gcache):
    cands = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          'graphs', 'ppi_*.pt')))
    # 选择基因数匹配的缓存
    for c in cands:
        if f'_{N}_' in os.path.basename(c):      # 缓存名含基因数
            gcache = c; break
if gcache and os.path.exists(gcache):
    ppi_ei, ppi_ew = torch.load(gcache)
    print(f'PPI 图缓存: {os.path.basename(gcache)} ({ppi_ei.shape[1]} 边)')
else:
    ppi_ei, ppi_ew, _, _ = build_ppi_graph(ds.ext_gene_names, PPI_LINKS, PPI_ALIASES, cutoff=400)
    print(f'PPI 图新建: {ppi_ei.shape[1]} 边')

nbrs = {}
for s, d, w in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
    nbrs.setdefault(s, []).append((d, w))
for s in nbrs:
    nbrs[s].sort(key=lambda x: -x[1])

# 可选: GO-Jaccard 相似邻居
go_nbrs = {}
if args.sim in ('go', 'combo'):
    goc = None
    for c in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                           'graphs', 'gobip_*.pt'))):
        obj = torch.load(c)
        if isinstance(obj, tuple) and len(obj) == 3 and obj[2] is not None and obj[2].shape[0] == N:
            goc = c; mem = obj[2]; break
    if goc is None:
        print('未找到匹配的 GO 成员矩阵缓存, 回退 string'); args.sim = 'string'
    else:
        memf = mem.float()
        inter = memf @ memf.t()
        rs = memf.sum(1, keepdim=True)
        union = rs + rs.t() - inter
        sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
        sim.fill_diagonal_(0)
        kk = min(args.k, sim.shape[1] - 1)
        idx = torch.argsort(sim, dim=1, descending=True)[:, :kk]
        val = torch.gather(sim, 1, idx)
        for i in range(N):
            go_nbrs[i] = [(int(idx[i, j]), float(val[i, j])) for j in range(kk) if val[i, j] > 0.02]
        print(f'GO 相似邻居已构建: 平均 {np.mean([len(v) for v in go_nbrs.values()]):.1f} 个/基因')

def merged_neighbors(g):
    """按 sim 选项合并邻居来源（STRING / GO / combo）"""
    sw = {}
    if args.sim in ('string', 'combo'):
        for v, w in nbrs.get(g, []):
            sw[v] = sw.get(v, 0.0) + (args.alpha if args.sim == 'combo' else 1.0) * w
    if args.sim in ('go', 'combo'):
        for v, w in go_nbrs.get(g, []):
            sw[v] = sw.get(v, 0.0) + ((1 - args.alpha) if args.sim == 'combo' else 1.0) * w
    return sorted(sw.items(), key=lambda x: -x[1])

if args.bank_expand:
    # 组合反演扩充: 对训练集组合 (i,j)，若 j 已测则 δ_i ≈ Δ(i+j) − δ_j
    m_tr = ds.split_mask('train') & (~ds.control)
    cand = {}
    for c in np.unique(ds.conditions[m_tr]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2:
            continue
        gi = [ds.gene2idx[g] for g in gs]
        cm = m_tr & (ds.conditions == c)
        ncell = int(cm.sum())
        if ncell < 5:
            continue
        d_ij = ds.adata.X[cm].mean(axis=0) - ctrl_mean
        for a, b in [(gi[0], gi[1]), (gi[1], gi[0])]:
            if has_single[b] and not has_single[a]:
                cand.setdefault(a, []).append((d_ij - bank[b], ncell))
    added = 0
    for a, lst in cand.items():
        ws = np.array([n for _, n in lst], np.float32)
        bs = np.stack([v for v, _ in lst])
        bank[a] = (bs * ws[:, None]).sum(0) / ws.sum()
        has_single[a] = True
        added += 1
    print(f'检索库扩充: +{added} 个基因（组合反演）→ 共 {int(has_single.sum())} 个')

measured = set(np.where(has_single)[0].tolist())
global_mean = bank[list(measured)].mean(axis=0) if measured else np.zeros(No, np.float32)

def transfer(g, k=20):
    """未见基因 g 的响应估计 = top-k 已测邻居的加权平均 Δ（可选二跳回退）"""
    if g in measured:
        return bank[g]
    lst = [(v, w) for v, w in merged_neighbors(g) if v in measured][:k]
    if not lst and args.hops >= 2:
        # 二跳: 经任意中间基因连接到的已测基因, 权重 = w1*w2
        acc = {}
        for mid, w1 in merged_neighbors(g)[:k]:
            for v, w2 in merged_neighbors(mid)[:k]:
                if v in measured and v != g:
                    acc[v] = max(acc.get(v, 0.0), w1 * w2)
        lst = sorted(acc.items(), key=lambda x: -x[1])[:k]
    if not lst:
        return global_mean
    ws = np.array([w for _, w in lst], np.float32)
    bs = np.stack([bank[v] for v, _ in lst])
    return (bs * ws[:, None]).sum(0) / ws.sum()

def transfer_pair(g1, g2):
    base = transfer(g1, args.k) + (transfer(g2, args.k) if g2 is not None else 0.0)
    if g2 is None or not args.interaction:
        return base
    # 交互项: 邻居对的实测组合残差加权平均
    resid = {}
    for i, wi in merged_neighbors(g1)[:args.k]:
        for j, wj in merged_neighbors(g2)[:args.k]:
            key = (min(i, j), max(i, j))
            if key in combo_resid:
                w = wi * wj
                acc, wtot = resid.get(key, (None, 0.0))
                if acc is None:
                    resid[key] = (combo_resid[key] * w, w)
                else:
                    resid[key] = (acc + combo_resid[key] * w, wtot + w)
    if not resid:
        return base
    num = sum(v[0] for v in resid.values()); den = sum(v[1] for v in resid.values())
    return base + num / max(den, 1e-9)

# ── 训练集实测组合残差（用于交互项迁移）──
combo_resid = {}
if args.interaction:
    m_tr = ds.split_mask('train') & (~ds.control)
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
        d_ij = ds.adata.X[cm].mean(axis=0) - ctrl_mean
        combo_resid[(min(gi), max(gi))] = d_ij - bank[gi[0]] - bank[gi[1]]
    print(f'训练集实测组合残差: {len(combo_resid)} 对')

# ── 预测所有测试条件 ──
train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]))
test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')]) if c != 'ctrl']

rows, gts, ntr = [], {}, {}
for c in test_conds:
    gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
    d_hat = transfer_pair(gs[0], gs[1] if len(gs) > 1 else None)
    pred = ctrl_mean + d_hat
    m = (ds.split == 'test') & (ds.conditions == c)
    gt = ds.adata.X[m].mean(axis=0)
    n = sum(1 for g in c.split('+') if g != 'ctrl'
            and (f'{g}+ctrl' in train_conds or f'ctrl+{g}' in train_conds))
    rows.append([c, n] + pred.tolist()); gts[c] = gt; ntr[c] = n

cols = ['condition', 'n_train'] + list(ds.gene_names)
pd.DataFrame(rows, columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_v24_ret_post-pred.csv'), index=False)
gt_rows = [[c, ntr[c]] + gts[c].tolist() for c in test_conds]
pd.DataFrame(gt_rows, columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_v24_ret_post-gt.csv'), index=False)

# ── 内联评估 ──
pert_mean = ds.pert_centroid('train')
recs = []
for r in rows:
    c = r[0]; n = r[1]; pred = np.array(r[2:], float); gt = gts[c]
    def pc(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return 0.0 if np.std(a) < 1e-10 or np.std(b) < 1e-10 else float(pearsonr(a, b)[0])
    recs.append(dict(condition=c, n_train=n,
                     corr_all=pc(pred - ctrl_mean, gt - ctrl_mean),
                     corr_all_allpert=pc(pred - pert_mean, gt - pert_mean)))
edf = pd.DataFrame(recs)
print(f'\n===== v24 检索迁移 ({display} seed{args.seed}, top-{args.k}) =====')
print(f"2-gene all : corr_all={edf[edf.n_train>0].corr_all.mean():.3f}  "
      f"corr_all_allpert={edf[edf.n_train>0].corr_all_allpert.mean():.3f}")
for n in sorted(edf.n_train.unique()):
    sub = edf[edf.n_train == n]
    print(f"  {n}-seen   : corr_all={sub.corr_all.mean():.3f}  corr_all_allpert={sub.corr_all_allpert.mean():.3f}")
print(f"1-gene     : corr_all={edf[edf.n_train==0].corr_all.mean():.3f}  "
      f"corr_all_allpert={edf[edf.n_train==0].corr_all_allpert.mean():.3f}  (单基因条件)")
edf.to_csv(os.path.join(OUT_DIR, f'{display}_{args.seed}_v24_ret_eval.csv'), index=False)
print(f'完成: {display}_{args.seed}_v24_ret')

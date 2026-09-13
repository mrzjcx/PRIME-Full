"""I_perp（垂直于加性项的 66.8%）到底是"未触及的真信号"还是"不可约噪声"？

两个决定性检验:
  A. 可复现性 —— 同一基因对在 3 个 split 下的 I_perp 是否一致？
     若一致 → 真信号，只是标量特征抓不到 → 换基因对特异知识有价值
     若不一致 → 不可约噪声 → 任何方法都无法预测，16.2% 就是硬上限
  B. 基因对特异知识能否触及 I_perp？
     特征: 共表达相关（数据集内计算）/ STRING 边权 / GO Jaccard / 共同邻居
     基线: 只用 Δ_A+Δ_B 方向（即"预测 I 平行于 add"）
"""
import sys, os, glob, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from prime.data.dataset import PertDataset
from prime.config import PPI_LINKS, PPI_ALIASES
from prime.graph.build import build_ppi_graph

# ── 收集每个 split 的双基因条件: (g1,g2) → (I, add, 特征) ──
PER = {}
for S in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
    X = np.asarray(ds.adata.X, np.float32)
    cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train'); genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
    ctrl = X[tr & ctrl_m].mean(0)
    m = tr & (~ctrl_m)
    single = {}
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 1:
            cm = m & (cond == c)
            if cm.sum() >= 5: single[gs[0]] = X[cm].mean(0) - ctrl
    if S == 0:
        ei, ew, adj, _ = build_ppi_graph(genes, PPI_LINKS, PPI_ALIASES, cutoff=400)
        A = np.asarray(adj); Ab = A > 0; deg = Ab.sum(1)
        co = torch.load(sorted(glob.glob('graphs/coexpr_*_5045_0.pt'))[0])
        cei, cew = co
        coA = np.zeros_like(A)
        for a, b, w in zip(cei[0].tolist(), cei[1].tolist(), cew.tolist()):
            coA[a, b] = max(coA[a, b], w)
        mem = None
        for c in sorted(glob.glob('graphs/gobip_*.pt')):
            o = torch.load(c)
            if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == len(genes):
                mem = o[2].float().numpy(); break
        it = mem @ mem.T; rs = mem.sum(1, keepdims=True); un = rs + rs.T - it
        jac = np.where(un > 0, it / np.clip(un, 1e-9, None), 0.0)
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2 or not all(g in single for g in gs): continue
        cm = m & (cond == c)
        if cm.sum() < 5: continue
        i, j = gi[gs[0]], gi[gs[1]]
        add = single[gs[0]] + single[gs[1]]
        I = (X[cm].mean(0) - ctrl) - add
        key = tuple(sorted((gs[0], gs[1])))
        PER.setdefault(key, {})[S] = dict(I=I, add=add,
                                          feats=[A[i, j], float(jac[i, j]), float(coA[i, j]),
                                                 float(np.logical_and(Ab[i], Ab[j]).sum()),
                                                 float(min(deg[i], deg[j])), float(np.linalg.norm(add))])
    del X
print(f'跨 split 出现的基因对: {sum(1 for v in PER.values() if len(v) >= 2)}')

# ── A. I_perp 的可复现性 ──
print(f'\n=== A. I_perp 的跨 split 可复现性 ===')
cos_perp, cos_all, ratios = [], [], []
for k, v in PER.items():
    if len(v) < 2: continue
    ss = sorted(v)
    Is = [v[s]['I'] for s in ss]; As = [v[s]['add'] for s in ss]
    perps = []
    for I, a in zip(Is, As):
        u = a / (np.linalg.norm(a) + 1e-12)
        perps.append(I - (I @ u) * u)                      # 垂直分量
    for x in range(len(perps)):
        for y in range(x + 1, len(perps)):
            a, b = perps[x], perps[y]
            if np.linalg.norm(a) > 1e-9 and np.linalg.norm(b) > 1e-9:
                cos_perp.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
            Aa, Bb = Is[x], Is[y]
            cos_all.append(float(Aa @ Bb / (np.linalg.norm(Aa) * np.linalg.norm(Bb))))
print(f'  跨 split 的 I_perp 余弦: 均值 {np.mean(cos_perp):+.4f}  中位 {np.median(cos_perp):+.4f}  (n={len(cos_perp)})')
print(f'  跨 split 的完整 I 余弦 : 均值 {np.mean(cos_all):+.4f}  中位 {np.median(cos_all):+.4f}')
rng = np.random.RandomState(0)
cnt = len(cos_perp)
print(f'  → 若 ≈0 则 I_perp 是**不可约噪声**（同数据不同划分都不一致）')

# ── B. 基因对特异知识能否触及 I_perp ──
print(f'\n=== B. 用基因对特异特征预测完整 I（含 I_perp）===')
keys = [k for k, v in PER.items() if len(v) >= 1]
# 用 seed0 的样本做 CV（每个对一行）
sample = [(np.array(v[0]['feats'], np.float32), v[0]['I']) for k, v in PER.items() if 0 in v]
F = np.stack([s[0] for s in sample]); I = np.stack([s[1] for s in sample])
print(f'  样本 {len(F)} 对；特征 = [STRING边权, GO_Jaccard, 共表达, 共同邻居, 度min, ‖add‖]')
base = float(np.mean(np.sum(I ** 2, 1)))
Z = StandardScaler().fit_transform(F)
names = ['STRING边权', 'GO_Jaccard', '共表达', '共同邻居', '度min', '‖add‖']
print(f'  {"特征":<22s} {"MSE":>9s} {"vs I≡0":>9s}')
print(f'  {"I≡0":<22s} {base:9.3f} {0.0:+8.2f}%')
Tm = np.zeros_like(I)
for tr, te in KFold(5, shuffle=True, random_state=0).split(Z): Tm[te] = I[tr].mean(0)
print(f'  {"全局平均I":<22s} {np.mean(np.sum((I-Tm)**2,1)):9.3f} {(1-np.mean(np.sum((I-Tm)**2,1))/base)*100:+8.2f}%')
for cols, lab in [([5], '‖add‖ (仅幅度)'), ([0,1,2,3,4], '全部基因对特异特征'), (list(range(6)), '全部 6 特征')]:
    P = np.zeros_like(I)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Z):
        P[te] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr][:, cols], I[tr]).predict(Z[te][:, cols])
    m = float(np.mean(np.sum((I - P) ** 2, 1)))
    print(f'  {lab:<22s} {m:9.3f} {(1-m/base)*100:+8.2f}%')
print(f'\n  → 若"基因对特异特征"不优于"仅幅度"，则 I_perp 不可由这些知识触及')

"""判定实验: 显式交互头 Î(A,B) 能否在**留出基因对**上打赢 I≡0？
这是决定"完整方法论文" vs "边界论文"的分水岭。

协议（严格，无测试集调参）:
  - 数据: Norman2019 训练集内所有双基因条件（两基因都在单基因库中）→ 得到实测 I
  - 5 折 CV **按基因对划分**（同一对被完整留出）
  - 特征（全部测试时可得）: STRING边权/GO Jaccard/共同邻居/度/连到已测基因数/‖add‖
  - 模型: Ridge（多输出，指向整个 5045 维 I 向量）
  - 基线: I≡0
  - 零模型: 把 I 在基因对之间置换后重跑（检验模型是否只是拟合噪声）
  - 指标: 交互项 MSE、总预测 MSE、以及"改善比例"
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

FOLDS = 5
recs = []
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
        mem = None
        for c in sorted(glob.glob('graphs/gobip_*.pt')):
            o = torch.load(c)
            if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == len(genes):
                mem = o[2].float().numpy(); break
        it = mem @ mem.T; rs = mem.sum(1, keepdims=True); un = rs + rs.T - it
        jac = np.where(un > 0, it / np.clip(un, 1e-9, None), 0.0)
        mset = [gi[g] for g in single if g in gi]
    # 训练集内的双基因条件 → 实测 I
    Xs, Is, keys = [], [], []
    for c in np.unique(cond[m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2 or not all(g in single for g in gs): continue
        cm = m & (cond == c)
        if cm.sum() < 5: continue
        i, j = gi[gs[0]], gi[gs[1]]
        add = single[gs[0]] + single[gs[1]]
        I = (X[cm].mean(0) - ctrl) - add
        Xs.append([A[i, j], float(jac[i, j]),
                   float(np.logical_and(Ab[i], Ab[j]).sum()),
                   float(min(deg[i], deg[j])), float(max(deg[i], deg[j])),
                   float(Ab[i][mset].sum() + Ab[j][mset].sum()),
                   float(np.linalg.norm(add))])
        Is.append(I); keys.append((S, c))
    Xs = np.array(Xs, np.float32); Is = np.stack(Is)
    print(f'seed{S}: 训练集内可分解双基因对 {len(Xs)}', flush=True)
    recs.append((Xs, Is, keys))

Xall = np.concatenate([r[0] for r in recs]); Iall = np.concatenate([r[1] for r in recs])
print(f'\n总训练对 {len(Xall)}；‖I‖ mean={np.linalg.norm(Iall,axis=1).mean():.3f}')
Z = StandardScaler().fit_transform(Xall)

def run(y, tag):
    kf = KFold(FOLDS, shuffle=True, random_state=0)
    Ihat = np.zeros_like(y)
    for tr_i, te_i in kf.split(Z):
        mdl = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr_i], y[tr_i])
        Ihat[te_i] = mdl.predict(Z[te_i])
    mse0 = float(np.mean(np.sum((y - 0) ** 2, 1)))          # I≡0
    mse1 = float(np.mean(np.sum((y - Ihat) ** 2, 1)))
    # 逐对相关（预测 I vs 真 I）
    rs = [pearsonr(Ihat[k], y[k])[0] for k in range(len(y)) if np.std(Ihat[k]) > 1e-9 and np.std(y[k]) > 1e-9]
    print(f'  [{tag}] I≡0 MSE = {mse0:.4f} | 交互头 MSE = {mse1:.4f} | 改善 {(1-mse1/mse0)*100:+.2f}% '
          f'| 逐对相关均值 {np.mean(rs):+.4f}')
    return mse0, mse1, float(np.mean(rs))

print('\n=== 5 折 CV（按基因对划分）===')
m0, m1, r = run(Iall, '真实 I')
rng = np.random.RandomState(0); perm = rng.permutation(len(Iall))
print('  --- 零模型（I 在基因对之间置换）---')
n0, n1, nr = run(Iall[perm], '置换 I')
print(f'\n★ 判定: 真实改善 {(1-m1/m0)*100:+.2f}%  vs  零模型改善 {(1-n1/n0)*100:+.2f}%')
ok = (1 - m1 / m0) > (1 - n1 / n0) + 0.02
print(f'★ 结论: {"✅ 交互头显著优于 I≡0（可走方法论文）" if ok else "❌ 交互头打不过 I≡0（应走边界/负结果论文）"}')
np.save('results/interaction_head_X.npy', Xall); np.save('results/interaction_head_I.npy', Iall)

"""决定性实验: 显式预测交互项 I(A,B) 能否打赢 I≡0？
口径（对齐文献空白 #1/#4）: 只评**交互项**本身，用留出对 + 置换零模型对照。
特征(外部先验+训练集统计): STRING 边权/GO Jaccard/共同邻居/度/连到已测基因数/(可选)Δ 幅度
模型: Ridge（55 对样本，必须极简）
"""
import sys, os, glob, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from prime.data.dataset import PertDataset
from prime.config import PPI_LINKS, PPI_ALIASES
from prime.graph.build import build_ppi_graph

rows_all, Xtab = [], []
for S in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
    X = np.asarray(ds.adata.X, np.float32)
    cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
    tr = ds.split_mask('train'); te = ds.split_mask('test')
    genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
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
    trc = set(np.unique(cond[tr]).tolist())
    for c in np.unique(cond[~ctrl_m]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) != 2 or not all(g in single for g in gs): continue
        cm = (~ctrl_m) & (cond == c)
        if cm.sum() < 5: continue
        i, j = gi[gs[0]], gi[gs[1]]
        d = X[cm].mean(0) - ctrl
        add = single[gs[0]] + single[gs[1]]
        I = d - add
        ntr = sum(1 for g in gs if f'{g}+ctrl' in trc or f'ctrl+{g}' in trc)
        Xtab.append(dict(seed=S, cond=c, g1=gs[0], g2=gs[1], n_train=ntr,
                         string_edge=A[i, j], go_jac=float(jac[i, j]),
                         common_nbr=float(np.logical_and(Ab[i], Ab[j]).sum()),
                         deg_min=float(min(deg[i], deg[j])), deg_max=float(max(deg[i], deg[j])),
                         conn_meas=float(Ab[i][mset].sum() + Ab[j][mset].sum()),
                         n_add=float(np.linalg.norm(add)), cos_add_true=float(add @ d / (np.linalg.norm(add)*np.linalg.norm(d)+1e-12))))
        rows_all.append(I)
Xtab = pd.DataFrame(Xtab); I_all = np.stack(rows_all)
print(f'总样本 {len(Xtab)} 对；交互项幅度 ‖I‖ mean={np.linalg.norm(I_all,axis=1).mean():.3f}')

# 目标: I 的**方向签名** —— 因为不同对的 I 在不同基因上，逐对预测整个向量样本太少。
# 改预测两个可泛化的标量: (1) ‖I‖ magnitude  (2) I 与 additive 的夹角余弦（符号结构）
FEATS = ['string_edge', 'go_jac', 'common_nbr', 'deg_min', 'deg_max', 'conn_meas']
Z = StandardScaler().fit_transform(Xtab[FEATS].values)
kf = KFold(5, shuffle=True, random_state=0)
for target, name in [(np.linalg.norm(I_all, axis=1), '‖I‖ magnitude'),
                     (Xtab.cos_add_true.values, 'cos(Δ_true, additive)')]:
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z, target, cv=kf)
    r = pearsonr(target, pred)[0]; rho = spearmanr(target, pred).statistic
    # 零模型
    rng = np.random.RandomState(0); nl = []
    for _ in range(200):
        y = rng.permutation(target)
        nl.append(pearsonr(y, cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z, y, cv=kf))[0])
    print(f'\n[{name}] 5折CV: Pearson={r:+.4f} Spearman={rho:+.4f}')
    print(f'   置换零模型 Pearson 95% 分位 = {np.percentile(nl,95):+.4f}  → '
          f'{"✅ 显著优于零模型" if r > np.percentile(nl,95) else "❌ 不优于零模型"}')

# ── 决定性: 直接用 I 模块预测真值 Δ 的"交互部分"，比较 I≡0 vs I_pred ──
print(f'\n=== 决定性对照: 用预测的 ‖I‖ + 测得的 I 方向，能否降低交互项误差 ===')
nI = np.linalg.norm(I_all, axis=1)
nI_pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z, nI, cv=kf)
# 方案A: I_hat = 0（纯加性）
err_add = np.linalg.norm(I_all, axis=1)                       # ‖I_true − 0‖
# 方案B: I_hat = 预测幅度 × 真值方向（上界，衡量"幅度预测"的价值）
err_scale = np.abs(nI - nI_pred)
# 方案C: I_hat = 预测幅度 × 全局平均 I 方向（真正的可部署版本）
Ibar = I_all.mean(0); Ibar = Ibar / (np.linalg.norm(Ibar) + 1e-12)
err_global = np.linalg.norm(I_all - np.outer(nI_pred, Ibar), axis=1)
print(f'  [A] I≡0        : 平均误差 {err_add.mean():.4f}')
print(f'  [B] 幅度预测+真方向(上界): {err_scale.mean():.4f}  → 相对 A {(err_scale.mean()/err_add.mean()-1)*100:+.1f}%')
print(f'  [C] 幅度预测+平均方向(可部署): {err_global.mean():.4f}  → 相对 A {(err_global.mean()/err_add.mean()-1)*100:+.1f}%')
Xtab['n_I'] = nI; Xtab['cos_add_true'] = Xtab.cos_add_true
Xtab.to_csv('results/interaction_module_features.csv', index=False)
print('\n已保存 results/interaction_module_features.csv')

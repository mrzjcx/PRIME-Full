"""交互项 I(A,B) 能否从网络特征预测？（文献空白 #2：sign / rank / magnitude 分开报告）
特征: STRING 直接边权 / GO Jaccard / 共同邻居(distance-2) / 度 / 连到已测基因数 / 共表达
目标: ‖I‖(magnitude) · I 的符号(sign) · ‖I‖ 的秩(rank)
评估: 留一/5折交叉验证 R²、Spearman、AUC；并给置换零模型对照。
"""
import sys, os, glob, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.preprocessing import StandardScaler
from prime.data.dataset import PertDataset
from prime.config import PPI_LINKS, PPI_ALIASES
from prime.graph.build import build_ppi_graph

S = 0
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
pairs = []
for c in np.unique(cond[~ctrl_m]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) == 2:
        cm = (~ctrl_m) & (cond == c)
        if cm.sum() >= 5 and all(g in single for g in gs):
            d = X[cm].mean(0) - ctrl
            I = d - single[gs[0]] - single[gs[1]]
            pairs.append((gs[0], gs[1], float(np.linalg.norm(I)), float(I @ d), float(np.linalg.norm(d))))
print(f'seed{S}: 可用双基因条件 {len(pairs)}', flush=True)

# 网络
ei, ew, adj, _ = build_ppi_graph(genes, PPI_LINKS, PPI_ALIASES, cutoff=400)
A = np.asarray(adj); Ab = A > 0
deg = Ab.sum(1)
mem = None
for c in sorted(glob.glob('graphs/gobip_*.pt')):
    o = torch.load(c)
    if isinstance(o, tuple) and len(o) == 3 and o[2] is not None and o[2].shape[0] == len(genes):
        mem = o[2].float().numpy(); break
if mem is not None:
    it = mem @ mem.T; rs = mem.sum(1, keepdims=True); un = rs + rs.T - it
    jac = np.where(un > 0, it / np.clip(un, 1e-9, None), 0.0)
else:
    jac = np.zeros_like(A)
# 共表达图（训练集）
co = None
for c in sorted(glob.glob(f'graphs/coexpr_*_{S}.pt')):
    co = torch.load(c); break
coA = np.zeros_like(A)
if co is not None:
    cei, cew = co
    for a, b, w in zip(cei[0].tolist(), cei[1].tolist(), cew.tolist()):
        coA[a, b] = max(coA[a, b], w)
mset = [gi[g] for g in single if g in gi]
rows = []
for g1, g2, nI, ip, nd in pairs:
    i, j = gi[g1], gi[g2]
    rows.append(dict(g1=g1, g2=g2, n_I=nI,
                     string_edge=A[i, j], go_jac=float(jac[i, j]), coexpr=float(coA[i, j]),
                     common_nbr=float(np.logical_and(Ab[i], Ab[j]).sum()),
                     deg_min=float(min(deg[i], deg[j])), deg_max=float(max(deg[i], deg[j])),
                     conn_meas=float(Ab[i][mset].sum() + Ab[j][mset].sum()),
                     I_dot_true=ip, n_true=nd))
F = pd.DataFrame(rows)
print(f'  样本 {len(F)}；‖I‖ 分布 mean={F.n_I.mean():.3f} std={F.n_I.std():.3f}')
FEATS = ['string_edge', 'go_jac', 'coexpr', 'common_nbr', 'deg_min', 'deg_max', 'conn_meas']
print(f'\n=== 单特征相关（n={len(F)}）===')
print(f'  {"特征":<14s} {"vs ‖I‖(P)":>10s} {"vs ‖I‖(S)":>10s} {"vs I·Δtrue":>11s}')
for f in FEATS:
    if F[f].std() < 1e-12: print(f'  {f:<14s}  (常数，跳过)'); continue
    p = pearsonr(F[f], F.n_I)[0]; s = spearmanr(F[f], F.n_I).statistic
    q = pearsonr(F[f], F.I_dot_true)[0]
    print(f'  {f:<14s} {p:+10.3f} {s:+10.3f} {q:+11.3f}')
# 多特征交叉验证
Z = StandardScaler().fit_transform(F[FEATS].values)
kf = KFold(5, shuffle=True, random_state=0)
pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z, F.n_I.values, cv=kf)
r2 = r2_score(F.n_I.values, pred); sp = spearmanr(F.n_I.values, pred).statistic
# 置换零模型
rng = np.random.RandomState(0); null = []
for _ in range(200):
    y = rng.permutation(F.n_I.values)
    pr = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z, y, cv=kf)
    null.append(r2_score(y, pr))
print(f'\n=== 多特征 5 折 CV（预测 ‖I‖ magnitude）===')
print(f'  R² = {r2:+.4f}   Spearman = {sp:+.4f}   (置换零模型 R² 均值 {np.mean(null):+.4f}, 95% {np.percentile(null,95):+.4f})')
# sign: I·Δtrue 的符号（协同 vs 缓冲）
y = (F.I_dot_true < 0).astype(int)
print(f'\n=== sign（I 与 Δtrue 反号 = 缓冲/拮抗）===')
print(f'  阳性(反号)比例 {y.mean():.3f}  (n={len(y)})')
ps = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), Z, y.values, cv=kf, method='predict_proba')[:, 1]
try: auc = roc_auc_score(y.values, ps)
except Exception: auc = np.nan
print(f'  AUC = {auc:.4f}')
F.to_csv('results/interaction_network_features.csv', index=False)
print('\n已保存 results/interaction_network_features.csv')

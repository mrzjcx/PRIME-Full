"""逐步 trace 一个真实 0-seen 条件，用于说明 PRIME-F-M 的 3 个模块在做什么。"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from experiments.pruned_model import PrunedRetrievalModel

COND = sys.argv[1] if len(sys.argv) > 1 else 'MAP2K3+MAP2K6'
ds = PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
m = PrunedRetrievalModel(ds, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5', k=15, calib=True)
genes = list(ds.ext_gene_names)
te = ds.split_mask('test')
trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())

print(f'\n{"="*78}\n条件: {COND}\n{"="*78}')
gi = [ds.gene2idx[g] for g in COND.split('+')]
print(f'输入: 两个基因索引 {gi} = {COND.split("+")}')
for g in COND.split('+'):
    i = ds.gene2idx[g]
    print(f'  {g:10s} idx={i:5d}  在响应库中? {i in m.meas_set}  ‖X_n‖={np.linalg.norm(m.Xn[i]):.3f}')

# ① 响应库状态
print(f'\n① 响应库 B: {m.bank.shape}, 非零行 {len(m.meas)} 个')
print(f'   全局平均 Δ (兜底向量) ‖g_mean‖ = {np.linalg.norm(m.bank[m.meas].mean(0)):.4f}')

# ② 逐基因 kNN trace
for gname in COND.split('+'):
    g = ds.gene2idx[gname]
    print(f'\n② 基因 {gname} (idx={g}) 的 kNN 检索:')
    if g in m.meas_set:
        print('   已测 → 直接查库'); continue
    sim = m.Xn[m.meas] @ m.Xn[g]
    idx = np.argsort(-sim)[:m.k]
    w = np.clip(sim[idx], 0, None) ** 3
    print(f'   {"邻居基因":<12s} {"idx":>6s} {"cos":>8s} {"ω=cos³":>9s} {"权重占比":>9s}  ‖B[邻居]‖')
    for j, i in enumerate(idx):
        print(f'   {genes[m.meas[i]]:<12s} {m.meas[i]:6d} {sim[i]:8.4f} {w[j]:9.4f} '
              f'{w[j]/w.sum():9.1%}  {np.linalg.norm(m.bank[m.meas[i]]):.3f}')
    pct = w.sum() / np.clip(sim, 0, None).sum()
    print(f'   → top-15 占总正权重 {pct:.1%}')

# ③ 预测合成
d0 = m.delta_hat[gi[0]] ; d1 = m.delta_hat[gi[1]]
print(f'\n③ 幅度校准（全局同一个系数，已应用于上面所有 Δ̂）')
print(f'   ‖Δ̂({COND.split("+")[0]})‖ = {np.linalg.norm(d0):.4f}   ‖Δ̂({COND.split("+")[1]})‖ = {np.linalg.norm(d1):.4f}')
pred = m.predict_condition(gi)
gt = ds.adata.X[te & (ds.conditions == COND)].mean(0)
pert, ctrl = ds.pert_centroid('train'), ds.ctrl_mean('train')
print(f'   预测 x̂ = μ_ctrl + Δ̂₁ + Δ̂₂   ‖Δ̂_total‖={np.linalg.norm(pred-ctrl):.4f}')
print(f'   真值 ‖Δ_true‖={np.linalg.norm(gt-ctrl):.4f}   (比值 {np.linalg.norm(pred-ctrl)/np.linalg.norm(gt-ctrl):.3f})')
print(f'   Pearson(Δ̂, Δ_true | O_pert) = {pearsonr(pred-pert, gt-pert)[0]:.4f}  ← corr_all_allpert')
print(f'   Pearson(Δ̂, Δ_true | μ_ctrl) = {pearsonr(pred-ctrl, gt-ctrl)[0]:.4f}  ← corr_all')

# top-20 DE 对比
de = np.argsort(np.abs(gt-ctrl))[-20:]
print(f'\n   top-20 DE 基因（按真值）预测/真值:')
for i in de[:8]:
    print(f'     {genes[i]:<12s} pred Δ={pred[i]-ctrl[i]:+8.4f}  true Δ={gt[i]-ctrl[i]:+8.4f}')

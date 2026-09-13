"""深度模型与检索模型是否互补？以及融合是否只是"平均化"？"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset

def load_pred(disp, s, meth):
    f = f'results/{disp}_{s}_{meth}_post-pred.csv'
    if not os.path.exists(f): return None
    P = pd.read_csv(f); cols = [c for c in P.columns if c not in ('condition', 'n_train')]
    return {c: P[cols].values[i] for i, c in enumerate(P['condition'].values)}

for s in [0, 1, 2]:
    ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{s}.h5ad', seed=s, device='cpu')
    ctrl, pert = ds.ctrl_mean('train'), ds.pert_centroid('train')
    te = ds.split_mask('test'); trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
    cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
    zero = [c for c in cs if len([g for g in c.split('+') if g != 'ctrl']) == 2
            and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
    G = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in zero}
    R = load_pred('Norman2019', s, 'pf_p')      # 检索模型
    L = load_pred('Norman2019', s, 'v33')       # 深度(融合)模型
    V = load_pred('Norman2019', s, 'v31')
    def rho(pmap):
        return float(np.mean([pearsonr(pmap[c] - pert, G[c] - pert)[0] for c in zero]))
    print(f'--- seed{s}: 检索 {rho(R):.4f}  v33 {rho(L):.4f}  v31 {rho(V):.4f}')
    # 残差: 真值 Δ − 检索 Δ̂，看深度模型是否预测到了这部分
    rs_res = []
    for c in zero:
        resid_true = (G[c] - ctrl) - (R[c] - ctrl)          # 检索没解释掉的部分
        learned = (L[c] - ctrl) - (R[c] - ctrl)             # 深度模型相对检索的"增量"
        if np.std(resid_true) > 1e-9 and np.std(learned) > 1e-9:
            rs_res.append(pearsonr(learned, resid_true)[0])
    print(f'    深度模型增量 vs 检索残差的相关 = {np.mean(rs_res):+.4f} '
          f'(>0 表示深度模型确实补上了检索缺失的部分)')
    # 融合是否只是平均化: corr( (R+L)/2 ) vs 各自的理想权重
    best, bw = -9, None
    for w in np.arange(0, 1.01, 0.05):
        pr = {c: w * R[c] + (1 - w) * L[c] for c in zero}
        v = rho(pr)
        if v > best: best, bw = v, w
    print(f'    线性融合最优权重 w(检索)={bw:.2f} → {best:.4f}；纯检索 {rho(R):.4f}；'
          f'增益 {best - rho(R):+.4f}')

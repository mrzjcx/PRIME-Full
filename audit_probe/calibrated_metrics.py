"""按 Mejia et al. 2025 (arXiv 2506.22641, ICML) 实现"校准后指标":
  WMSE      = Σ_i w_i (Δ_true,i − Δ̂_i)^2         参考 = 全部扰动细胞均值 μ_all
  R²_w(Δ)   = 1 − Σ w_i(Δ_true,i−Δ̂_i)² / Σ w_i(Δ_true,i−Δ̄_w)²
  权重 w_i  = |t-score|(DEG vs Rest) → 归一化 → 平方 → 归一化
另加 mode-collapse 诊断: 预测的"条件间多样性" vs 真值的条件间多样性。
"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import ttest_ind
from prime.data.dataset import PertDataset

METHODS = ['pf_m', 'pf_p', 'pf_p_calib', 'v31', 'v33', 'gears', 'additive', 'nonctl-mean', 'matching-mean']
import os as _os
_SMOKE = _os.environ.get('SMOKE')
DS = {'Norman2019': ('/workspace/systema/data/norman2019/norman2019_{s}.h5ad', [0] if _SMOKE else [0, 1, 2]),
      }
if not _SMOKE:
    DS['ReplogleK562'] = ('/workspace/systema/data/replogle_k562/reploglek562_{s}.h5ad', [0])
    DS['Adamson2016'] = ('/workspace/systema/data/adamson2016/adamson2016_{s}.h5ad', [0, 1, 2])
    DS['ReplogleRPE1'] = ('data_new/replogle_rpe1/replogle_rpe1_{s}.h5ad', [0])
    DS['TianCRISPRi'] = ('data_new/tian_crispri/tian_crispri_{s}.h5ad', [0, 1, 2])
    DS['TianCRISPRa'] = ('data_new/tian_crispra/tian_crispra_{s}.h5ad', [0, 1, 2])

def _stats(M):
    n = M.shape[0]
    return n, M.mean(0), (M.var(0, ddof=1) if n > 1 else np.zeros(M.shape[1], np.float32))

def deg_weights_fast(n1, mu1, var1, n2, mu2, var2):
    """Welch t 的向量化版（rest 组的 mean/var/n 预计算一次）"""
    se2 = var1 / max(n1, 1) + var2 / max(n2, 1)
    t = (mu1 - mu2) / np.sqrt(np.maximum(se2, 1e-12))
    w = np.nan_to_num(np.abs(t), nan=0.0)
    if w.max() > w.min(): w = (w - w.min()) / (w.max() - w.min())
    else: w = np.zeros_like(w)
    w = w ** 2
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / len(w))

rows = []
for disp, (path, seeds) in DS.items():
    for s in seeds:
        ds = PertDataset(path.format(s=s), seed=s, device='cpu')
        X = np.asarray(ds.adata.X, np.float32)
        cond = np.asarray(ds.conditions); tr = ds.split_mask('train'); te = ds.split_mask('test')
        ctrl_m = ds.control.astype(bool)
        # μ_all = 全部扰动细胞均值（数据集全体，非仅训练集）—— 按论文定义
        mu_all = X[~ctrl_m].mean(0)
        trc = set(np.unique(cond[tr]).tolist())
        cs = [c for c in np.unique(cond[te]) if c != 'ctrl']
        two = [c for c in cs if len([g for g in c.split('+') if g != 'ctrl']) == 2]
        one = [c for c in cs if len([g for g in c.split('+') if g != 'ctrl']) == 1]
        ev = two if two else one                        # Norman 用 2-gene；单基因集用单基因
        if not ev: continue
        rest = X[~ctrl_m]
        n_rest, mu_rest, var_rest = _stats(rest)
        for meth in METHODS:
            f = f'results/{disp}_{s}_{meth}_post-pred.csv'
            if not os.path.exists(f): continue
            P = pd.read_csv(f); cols = [c for c in P.columns if c not in ('condition', 'n_train')]
            pm = {c: P[cols].values[i] for i, c in enumerate(P['condition'].values)}
            if not all(c in pm for c in ev): continue
            wmse, r2w, r2w_deg = [], [], []
            Pmat, Tmat = [], []
            for c in ev:
                m = te & (cond == c)
                gt = X[m].mean(0); p = pm[c]
                dt, dp = gt - mu_all, p - mu_all
                n_c, mu_c, var_c = _stats(X[m])
                w = deg_weights_fast(n_c, mu_c, var_c, n_rest, mu_rest, var_rest)
                wmse.append(float((w * (dt - dp) ** 2).sum()))
                dw = float((w * dt).sum())
                den = float((w * (dt - dw) ** 2).sum())
                r2w.append(1 - float((w * (dt - dp) ** 2).sum()) / den if den > 1e-12 else np.nan)
                Pmat.append(dp); Tmat.append(dt)
            Pmat, Tmat = np.stack(Pmat), np.stack(Tmat)
            # mode collapse: 条件间多样性 = 各条件预测两两余弦的平均（越高=越坍缩）
            def collapse(M):
                Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
                S = Mn @ Mn.T; iu = np.triu_indices(len(M), 1)
                return float(S[iu].mean())
            rows.append(dict(dataset=disp, seed=s, method=meth, n=len(ev),
                             WMSE=np.mean(wmse), R2w=np.nanmean(r2w),
                             collapse_pred=collapse(Pmat), collapse_true=collapse(Tmat)))
        print(f'{disp} s{s} done', flush=True)
df = pd.DataFrame(rows); df.to_csv('results/calibrated_metrics.csv', index=False)
print('\n===== 校准后指标 + mode collapse（跨 seed 平均）=====')
for disp in df.dataset.unique():
    sub = df[df.dataset == disp]
    t = sub.groupby('method')[['R2w', 'WMSE', 'collapse_pred', 'collapse_true']].mean().round(4)
    t['n'] = sub.groupby('method').n.sum()
    print(f'--- {disp} ---'); print(t.to_string()); print()

"""CARE 在 Kang 配对设计上的正式评测（LOSO 留一细胞状态）

对比:
  基线   global-mean Δ（对未见状态最朴素的预测）
  基线   cell-count 协变量
  负对照 shuffled 状态标签
  本方法 CARE 连续状态坐标条件化
  **不适用的 one-hot**（LOSO 下对新状态编码恒 0 → 结构上不可用）

输出: results/kang_care_eval.csv（逐状态）+ 汇总
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import anndata
from scipy.stats import pearsonr, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from care import StateConditioner

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/workspace/data/kang_normalized_hvg.h5ad')
ap.add_argument('--n-state', type=int, default=5)
ap.add_argument('--rank', type=int, default=None)
ap.add_argument('--out', default='results/kang_care_eval.csv')
args = ap.parse_args()

A = anndata.read_h5ad(args.data)
X = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
o = A.obs
ct = np.asarray(o['seurat_annotations'].astype(str).values)
stim = np.asarray(o['stim'].astype(str).values) == 'STIM'
types = sorted(set(ct))
mu_c, mu_s, nc = {}, {}, {}
for t in types:
    mc, ms = (ct == t) & (~stim), (ct == t) & stim
    if mc.sum() >= 50 and ms.sum() >= 50:
        mu_c[t], mu_s[t] = X[mc].mean(0), X[ms].mean(0)
        nc[t] = np.array([mc.sum(), ms.sum()], float)
keys = sorted(mu_c)
D = np.stack([mu_s[t] - mu_c[t] for t in keys])      # [C, G] 各状态的响应
C = np.stack([mu_c[t] for t in keys])                 # [C, G] 各状态的控制态
NC = np.stack([nc[t] for t in keys])
print(f'Kang: {X.shape[0]} 细胞, {X.shape[1]} 基因, {len(keys)} 个细胞状态')
print(f'  逐状态细胞数: ' + ', '.join(f'{t}={int(NC[i].sum())}' for i, t in enumerate(keys)))

rows = []
for i, t in enumerate(keys):
    tr = [j for j in range(len(keys)) if j != i]
    base = D[tr].mean(0)
    sc = StateConditioner(n_state=args.n_state, rank=args.rank).fit(C[tr], D[tr])
    pred_ctx = sc.predict(C[i], base=base)
    # 负对照: 打乱训练状态的响应标签
    rng = np.random.RandomState(0)
    sc_s = StateConditioner(n_state=args.n_state, rank=args.rank).fit(C[tr], D[tr][rng.permutation(len(tr))])
    pred_shuf = sc_s.predict(C[i], base=base)
    # 细胞数协变量（**单标量** min(n_ctrl, n_stim)，最朴素的"细胞数效应"代理）
    siz = NC.min(1, keepdims=True)                     # [C,1]
    sc_n = StateConditioner(n_state=1, rank=args.rank).fit(siz[tr], D[tr])
    pred_nc = sc_n.predict(siz[[i]], base=base)
    r = lambda p: pearsonr(p, D[i])[0] if np.std(p) > 1e-9 else 0.0
    rows.append(dict(state=t, n_ctrl=int(NC[i][0]), n_stim=int(NC[i][1]),
                     r_global_mean=r(base), r_CARE=r(pred_ctx),
                     r_cellcount=r(pred_nc), r_shuffled=r(pred_shuf),
                     gain_CARE=r(pred_ctx) - r(base),
                     gain_shuffled=r(pred_shuf) - r(base),
                     gain_cellcount=r(pred_nc) - r(base)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, args.out), index=False)

print(f'\n=== LOSO 逐状态结果 ===')
print(df.round(4).to_string(index=False))
g = df.gain_CARE.values; gs = df.gain_shuffled.values; gn = df.gain_cellcount.values
print(f'\n=== 汇总（{len(keys)} 个留出状态）===')
print(f'  global-mean 基线 corr : {df.r_global_mean.mean():.4f}')
print(f'  CARE 连续状态坐标     : {df.r_CARE.mean():.4f}')
print(f'  → 增益                : {g.mean():+.4f}  (逐状态 min {g.min():+.4f}, max {g.max():+.4f})')
print(f'  负对照 打乱标签       : {gs.mean():+.4f}')
print(f'  基线   细胞数协变量   : {gn.mean():+.4f}')
print(f'  one-hot（结构上不可用）: +0.0000')
try:
    p = mannwhitneyu(df.r_CARE, df.r_global_mean).pvalue
    print(f'\n  Mann-Whitney(CARE vs global-mean) p = {p:.4f}')
except Exception as e:
    print(f'  p 值计算失败: {e}')
print(f'\n已保存 {args.out}')

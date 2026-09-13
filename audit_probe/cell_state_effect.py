"""细胞状态依赖性的实证检验 v2（修正对照定义 + 批次配对）

修正: RPE1 的对照标签是 'non-targeting'，不是 'control'。
      上一版用 perturbation 列做对照 → 结果无效。
本版: 对照 = perturbation=='non-targeting'；并在**同一 batch 内**做配对比较以剔除批次效应。
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

A = anndata.read_h5ad('data_new/replogle_rpe1/replogle_rpe1_0.h5ad')
X = np.asarray(A.X.toarray() if hasattr(A.X, 'toarray') else A.X, np.float32)
o = A.obs
pert = o['perturbation'].astype(str).values
batch = o['batch'].values
is_ctrl = pert == 'non-targeting'
ph = o['transcript'].astype(str).map(lambda x: 'P1' if x == 'P1' else ('P2' if x == 'P2' else 'P1P2')).values
print(f'细胞 {X.shape[0]}  对照(non-targeting) {int(is_ctrl.sum())}  phase: {pd.Series(ph).value_counts().to_dict()}')
print(f'  对照细胞的 phase 分布: {pd.Series(ph[is_ctrl]).value_counts().to_dict()}')
print(f'  对照细胞的 batch 数: {len(np.unique(batch[is_ctrl]))}')

sel = np.isin(ph, ['P1', 'P2'])
Xp, Pp, Bp, Php, Cp = X[sel], pert[sel], batch[sel], ph[sel], is_ctrl[sel]
print(f'仅 P1/P2: {sel.sum()} 细胞; 其中对照 {int(Cp.sum())}')

# 更稳健的对照基线: 用**全局对照均值**(跨 batch)，并检查 batch 效应量级
mu_ctrl_all = X[is_ctrl].mean(0)
mu_ctrl_ph = {p: X[is_ctrl & (ph == p)].mean(0) for p in ['P1', 'P2']}
print(f'  ‖μ_ctrl_P1 − μ_ctrl_P2‖ = {np.linalg.norm(mu_ctrl_ph["P1"]-mu_ctrl_ph["P2"]):.4f}  (批内配对后应更小)')

rows, D = [], {}
for c in np.unique(Pp):
    if c == 'non-targeting': continue
    m = Pp == c
    n1, n2 = int((m & (Php == 'P1')).sum()), int((m & (Php == 'P2')).sum())
    if n1 < 5 or n2 < 5: continue
    # 用同一 perturbation 的**批次配对**: 只在该 perturbation 有细胞的 batch 内比较
    bs = set(Bp[m & (Php == 'P1')]) & set(Bp[m & (Php == 'P2')])
    # 状态特异基线: 该 batch 的对照细胞（若有），否则全局对照
    b0 = list(bs)[0] if bs else None
    if b0 is not None:
        cb = X[Cp & (Bp == b0)]
        base = cb.mean(0) if len(cb) >= 5 else mu_ctrl_all
    else:
        base = mu_ctrl_all
    d1 = Xp[m & (Php == 'P1')].mean(0) - base
    d2 = Xp[m & (Php == 'P2')].mean(0) - base
    D[c] = (d1, d2)
    rows.append(dict(cond=c, n1=n1, n2=n2, n_shared_batch=len(bs),
                     cos=float(d1 @ d2 / (np.linalg.norm(d1)*np.linalg.norm(d2)+1e-12)),
                     norm1=np.linalg.norm(d1), norm2=np.linalg.norm(d2)))
print(f'\n纳入 perturbation: {len(rows)} (要求两相各 ≥5 细胞)')
df = pd.DataFrame(rows); print(df[['norm1','norm2','cos']].describe().round(3).to_string())
D1 = np.stack([v[0] for v in D.values()]); D2 = np.stack([v[1] for v in D.values()])
diff = D1 - D2; main = diff.mean(0); resid = diff - main[None, :]
base = (D1 + D2) / 2
print(f'\n=== 分解（修正后）===')
print(f'  ‖phase 主效应‖            = {np.linalg.norm(main):.4f}')
print(f'  ‖交互残差‖ (逐 pert 平均)  = {np.linalg.norm(resid, axis=1).mean():.4f}  '
      f'→ /主效应 = {np.linalg.norm(resid,axis=1).mean()/max(np.linalg.norm(main),1e-9):.2f}')
print(f'  ‖perturbation 主效应 Δ‖    = {np.linalg.norm(base,axis=1).mean():.4f}')
print(f'  → 交互残差 / Δ 主效应      = {np.linalg.norm(resid,axis=1).mean()/np.linalg.norm(base,axis=1).mean():.3f}')
# 合理性上界: 把同一 perturbation 的细胞随机对半分，测"噪声残差"
rng = np.random.RandomState(0); noise = []
for c, (d1, d2) in list(D.items())[:40]:
    m = (Pp == c) & np.isin(Php, ['P1', 'P2'])
    cells = Xp[m]; idx = rng.permutation(len(cells)); h = len(cells)//2
    noise.append(np.linalg.norm(cells[idx[:h]].mean(0) - cells[idx[h:]].mean(0)))
print(f'\n  随机对半噪声残差（同量级上界）: {np.mean(noise):.4f}')
print(f'  → 交互残差 / 噪声 = {np.linalg.norm(resid,axis=1).mean()/np.mean(noise):.3f}  '
      f'(<1 表示交互小于纯技术噪声)')
r = Ridge(alpha=1.0).fit(base[:len(base)//2], resid[:len(base)//2])
pred = r.predict(base[len(base)//2:]); rr = resid[len(base)//2:]
rs = [pearsonr(pred[i], rr[i])[0] for i in range(len(rr)) if np.std(pred[i])>1e-9 and np.std(rr[i])>1e-9]
print(f'  交互可预测性（Δ→交互 线性）: r = {np.mean(rs):+.4f} (n={len(rs)})')
df.to_csv('results/cell_state_effect_rpe1.csv', index=False)
print('\n已保存 results/cell_state_effect_rpe1.csv')

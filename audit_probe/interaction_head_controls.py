"""交互头的严格对照矩阵（把"改善"的来源拆开）
  A  I≡0                     : 完全不加交互项
  B  Î = 全局平均 I          : 最朴素的交互项预测（无任何特征）
  C  Î = Ridge(网络特征)      : 本方法
  D  置换零模型               : 目标被置换后重跑 C（下界参考）
  E  Î = 真值 I 的均值投影    : 只能恢复"共同形状"的上界（诊断）
指标: 交互项 MSE（越低越好）+ 逐对相关
"""
import sys, os, glob, warnings, numpy as np, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

Xall = np.load('results/interaction_head_X.npy'); Iall = np.load('results/interaction_head_I.npy')
Z = StandardScaler().fit_transform(Xall); kf = KFold(5, shuffle=True, random_state=0)
print(f'样本 {len(Xall)} 对；‖I‖ 均值 {np.linalg.norm(Iall,axis=1).mean():.3f}')

def mse(That):
    return float(np.mean(np.sum((Iall - That) ** 2, 1)))
def pr(That):
    rs = [pearsonr(That[k], Iall[k])[0] for k in range(len(Iall))
          if np.std(That[k]) > 1e-9 and np.std(Iall[k]) > 1e-9]
    return float(np.mean(rs))

# B: 全局平均 I（5 折内用训练折的均值，避免泄漏）
That_mean = np.zeros_like(Iall)
for tr_i, te_i in kf.split(Z):
    That_mean[te_i] = Iall[tr_i].mean(0)
# C: Ridge(特征)
That_ridge = np.zeros_like(Iall)
for tr_i, te_i in kf.split(Z):
    m = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr_i], Iall[tr_i])
    That_ridge[te_i] = m.predict(Z[te_i])
# D: 置换零模型
rng = np.random.RandomState(0); Ip = Iall[rng.permutation(len(Iall))]
That_perm = np.zeros_like(Iall)
for tr_i, te_i in kf.split(Z):
    m = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr_i], Ip[tr_i])
    That_perm[te_i] = m.predict(Z[te_i])
# E: 只恢复共同形状（诊断上界）
Ibar = Iall.mean(0); n = np.linalg.norm(Ibar)
proj = (Iall @ Ibar) / (n ** 2 + 1e-12)
That_shape = np.outer(proj, Ibar)

base = mse(np.zeros_like(Iall))
rows = [('A  I≡0（无交互项）', base, pr(np.zeros_like(Iall)), '—'),
        ('B  全局平均 I（无特征）', mse(That_mean), pr(That_mean), None),
        ('C  Ridge(网络特征) ← 本方法', mse(That_ridge), pr(That_ridge), None),
        ('D  置换零模型', mse(That_perm), pr(That_perm), None),
        ('E  仅恢复共同形状（诊断）', mse(That_shape), pr(That_shape), None)]
print(f'\n{"策略":<34s} {"交互项MSE":>10s} {"vs I≡0":>9s} {"逐对相关":>9s}')
print('-' * 68)
for name, m_, p_, _ in rows:
    print(f'{name:<34s} {m_:10.4f} {(1-m_/base)*100:+8.2f}% {p_:+9.4f}')
print(f'\n★ 真正可归因于"网络特征"的增益 = C(D) − B = {(1-mse(That_ridge)/base)*100:+.2f}% − {(1-mse(That_mean)/base)*100:+.2f}% '
      f'= {(mse(That_mean)-mse(That_ridge))/base*100:+.2f}%')
print(f'★ C 相对 D（置换下界）净胜 = {(mse(That_perm)-mse(That_ridge))/base*100:+.2f}%')

"""交互头判定的稳健性复核: 多种 CV 划分 + 逐 seed + 更强的基线
基线梯度: I≡0  <  全局平均I  <  Ridge(特征)  <  (诊断)仅共同形状
"""
import sys, os, glob, warnings, numpy as np, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

Xall = np.load('results/interaction_head_X.npy'); Iall = np.load('results/interaction_head_I.npy')
print(f'样本 {len(Xall)} 对, 特征 {Xall.shape[1]}, ‖I‖ 均值 {np.linalg.norm(Iall,axis=1).mean():.3f}')
Z = StandardScaler().fit_transform(Xall)
base = float(np.mean(np.sum(Iall ** 2, 1)))

def eval_once(seed):
    kf = KFold(5, shuffle=True, random_state=seed)
    T_mean = np.zeros_like(Iall); T_ridge = np.zeros_like(Iall); T_perm = np.zeros_like(Iall)
    rng = np.random.RandomState(seed); Ip = Iall[rng.permutation(len(Iall))]
    for tr_i, te_i in kf.split(Z):
        T_mean[te_i] = Iall[tr_i].mean(0)                      # 全局平均 I
        T_ridge[te_i] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr_i], Iall[tr_i]).predict(Z[te_i])
        T_perm[te_i] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr_i], Ip[tr_i]).predict(Z[te_i])
    n = lambda T: float(np.mean(np.sum((Iall - T) ** 2, 1)))
    return n(T_mean), n(T_ridge), n(T_perm)

print(f'\n=== 多种 CV 划分（10 个随机种子）===')
res = np.array([eval_once(s) for s in range(10)])
for i, name in enumerate(['全局平均I', 'Ridge(网络特征)', '置换零模型']):
    imp = (1 - res[:, i] / base) * 100
    print(f'  {name:18s} MSE={res[:,i].mean():8.4f}±{res[:,i].std():.4f}  '
          f'改善 {imp.mean():+6.2f}% ± {imp.std():.2f}%')
net = (res[:, 0] - res[:, 1]) / base * 100
print(f'\n★ 网络特征的**净**增益（相对全局平均I）= {net.mean():+.2f}% ± {net.std():.2f}%  '
      f'（10 次划分全部为正: {bool((net>0).all())}）')

print(f'\n=== 逐 seed 复核（按 seed 分组 CV）===')
# 恢复 seed 标签（X 由 3 个 seed 拼接: 37/39/37）
groups = np.concatenate([np.full(37, 0), np.full(39, 1), np.full(37, 2)])
for g in [0, 1, 2]:
    m = groups == g
    if m.sum() < 10: continue
    Zg, Ig = Z[m], Iall[m]
    kf = KFold(min(5, m.sum() // 5), shuffle=True, random_state=0)
    T = np.zeros_like(Ig); Tm = np.zeros_like(Ig)
    for tr_i, te_i in kf.split(Zg):
        T[te_i] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Zg[tr_i], Ig[tr_i]).predict(Zg[te_i])
        Tm[te_i] = Ig[tr_i].mean(0)
    b = float(np.mean(np.sum(Ig ** 2, 1)))
    nz = float(np.mean(np.sum((Ig - T) ** 2, 1))); nm = float(np.mean(np.sum((Ig - Tm) ** 2, 1)))
    print(f'  seed{g} (n={m.sum():3d}): I≡0 基准 | 全局平均 {nm:.3f} ({(1-nm/b)*100:+.2f}%) | '
          f'Ridge {nz:.3f} ({(1-nz/b)*100:+.2f}%) | 净值 {((nm-nz)/b*100):+.2f}%')

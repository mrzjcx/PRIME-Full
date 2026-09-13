"""逐 seed 稳健复核 + 强正则对照（池化结论可能不成立，必须查清）"""
import numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

X = np.load('results/interaction_head_X.npy'); I = np.load('results/interaction_head_I.npy')
groups = np.concatenate([np.full(37, 0), np.full(39, 1), np.full(37, 2)])

def cv_eval(Z, Ig, alpha, n_rep=10):
    """返回 (I≡0基准, 全局平均MSE, Ridge MSE)"""
    b = float(np.mean(np.sum(Ig ** 2, 1)))
    ms, mr = [], []
    for sd in range(n_rep):
        kf = KFold(min(5, max(2, len(Ig) // 8)), shuffle=True, random_state=sd)
        Tm = np.zeros_like(Ig); Tr = np.zeros_like(Ig)
        for tr, te in kf.split(Z):
            Tm[te] = Ig[tr].mean(0)
            m = Ridge(alpha=alpha).fit(Z[tr], Ig[tr]); Tr[te] = m.predict(Z[te])
        ms.append(float(np.mean(np.sum((Ig - Tm) ** 2, 1))))
        mr.append(float(np.mean(np.sum((Ig - Tr) ** 2, 1))))
    return b, np.mean(ms), np.mean(mr), np.std(mr)

FEAT_NAMES = ['STRING边权', 'GO_Jaccard', '共同邻居', '度min', '度max', '连已测数', '‖add‖']
print(f'{"特征集":<34s} {"α":>6s} {"全局平均":>9s} {"Ridge":>9s} {"净值":>8s}')
print('-' * 74)
subsets = {'全部 7 特征': list(range(7)),
           '仅 4 个网络拓扑特征': [0, 1, 2, 5],
           '仅 ‖add‖（1 特征）': [6],
           '仅 GO+STRING': [0, 1]}
for sname, cols in subsets.items():
    for alpha in ([1.0, 100.0] if '全部' in sname else [10.0]):
        print(f'--- {sname} (α={alpha}) ---')
        for g in [0, 1, 2]:
            m = groups == g
            Z = StandardScaler().fit_transform(X[m][:, cols]); Ig = I[m]
            b, mm, mr, sd = cv_eval(Z, Ig, alpha)
            net = (mm - mr) / b * 100
            print(f'  seed{g} (n={m.sum():3d}): 基准={b:7.3f} 全局平均 {mm:7.3f} ({(1-mm/b)*100:+5.2f}%) '
                  f'Ridge {mr:7.3f} ({(1-mr/b)*100:+5.2f}%)  净值 {net:+6.2f}%')
        # 池化
        Z = StandardScaler().fit_transform(X[:, cols])
        b, mm, mr, sd = cv_eval(Z, I, alpha)
        print(f'  池化 (n=113): 基准={b:7.3f} 全局平均 {mm:7.3f} ({(1-mm/b)*100:+5.2f}%) '
              f'Ridge {mr:7.3f} ({(1-mr/b)*100:+5.2f}%)  净值 {(mm-mr)/b*100:+6.2f}%')

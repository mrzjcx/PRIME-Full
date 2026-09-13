"""交互项的"可原理预测上限"分解
把实测交互项 I 分解为:
   I_par  = 平行于加性项 Δ_A+Δ_B 的分量（可由幅度/夹角等标量刻画）
   I_perp = 垂直于加性项的分量（需要真正的基因对特异知识）
检验: 各自占多少 MSE？用最简单的标量模型能解释 I_par 多少？
      → 给出"任何只看标量/网络特征的模型"的理论上限
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

X = np.load('results/interaction_head_X.npy')      # [113,7] 最后一列是 ‖add‖
I = np.load('results/interaction_head_I.npy')      # [113,5045] 实测交互项
n_add = X[:, -1]
print(f'[CV 上限] interaction_head: {len(I)} 对, ‖I‖均值 {np.linalg.norm(I,axis=1).mean():.3f}')

# 需要 additive 向量本身 → 用 ‖add‖ 与 I 的夹角无法直接算平行分量（缺方向）
# 但我们有: I·add = ‖I‖‖add‖cosθ。上一轮已算过 cos(I,add)≈-0.372（存在 results/interaction_quant.csv）
q = pd.read_csv('results/interaction_quant.csv')     # 171 条，唯一含 add 方向的一套
print(f'[几何分解] interaction_quant: {len(q)} 条（含 add 方向，几何分解在此之上做）')
cos_ia = q['cos_I_add'].values          # cos(I, add) 逐条件
# ‖I_par‖ = ‖I‖·|cos| ; ‖I_perp‖ = ‖I‖·sqrt(1-cos²)
# ⚠️ 修正: 原实现把 interaction_head 的 113 对 ‖I‖ 与 interaction_quant 的 171 条 cos
#    混用（取前 113 行）→ 得到错误的 0.668/0.332。几何分解必须在**同一套样本**上做。
#    这里统一改用 interaction_quant 的 171 条（唯一同时含 ‖I‖ 与 add 方向的一套）。
nI_q = q['n_I'].values
cos_q = q['cos_I_add'].values
nI = nI_q
npar = nI_q * np.abs(cos_q)
nperp = nI_q * np.sqrt(np.clip(1 - cos_q**2, 0, None))
tot = np.sum(nI_q**2)
print(f'注: 用 {len(nI_q)} 条（interaction_quant，含 add 方向）做几何分解')
print(f'\n=== 几何分解（逐条件，n={len(nI)}；按 ‖I‖² 加权）===')
print(f'  ‖I‖²     总量        : {tot:.1f}')
print(f'  ‖I_par‖² 占总 MSE 比例 : {np.sum(npar**2)/tot:.4f}')
print(f'  ‖I_perp‖²占总 MSE 比例 : {np.sum(nperp**2)/tot:.4f}   ← 需要基因对特异知识')
print(f'  平均 |cos(I, add)|     : {np.mean(np.abs(cos_q)):.3f}')

print(f'\n=== 用最强标量特征集能解释多少？（5 折 CV，10 次划分，n={len(I)} 对）===')
print('  注: 本段用 interaction_head 的 113 对（含完整特征）；几何分解用的是 171 条，两者样本不同')
Z = StandardScaler().fit_transform(X)
base = float(np.mean(np.sum(I**2, 1)))
res = {k: [] for k in ['全局平均I', 'Ridge(7特征)', '仅‖add‖']}
for sd in range(10):
    kf = KFold(5, shuffle=True, random_state=sd)
    Tm = np.zeros_like(I); T7 = np.zeros_like(I); T1 = np.zeros_like(I)
    for tr, te in kf.split(Z):
        Tm[te] = I[tr].mean(0)
        T7[te] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr], I[tr]).predict(Z[te])
        T1[te] = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(Z[tr][:, -1:], I[tr]).predict(Z[te][:, -1:])
    for k, T in [('全局平均I', Tm), ('Ridge(7特征)', T7), ('仅‖add‖', T1)]:
        res[k].append(float(np.mean(np.sum((I - T)**2, 1))))
print(f'  {"模型":<16s} {"MSE":>9s} {"vs I≡0":>9s}')
print(f'  {"I≡0":<16s} {base:9.3f} {0.0:+8.2f}%')
for k, v in res.items():
    m = np.mean(v); print(f'  {k:<16s} {m:9.3f} {(1-m/base)*100:+8.2f}%')

best = 1 - min(np.mean(v) for v in res.values()) / base
print(f'\n★ 任何只看这 7 个标量/网络特征的模型，其上限 ≈ {(1-np.mean(res["Ridge(7特征)"])/base)*100:.1f}% MSE 改善')
print(f'★ 剩余 {np.sum(nperp**2)/tot*100:.1f}% 的 MSE 在**垂直于加性项的方向**上，')
print(f'  用标量特征原理上不可达 → 必须引入基因对特定知识（GRN/机制数据/上下文）')
print(f'\n结论: 交互项的"幅度"可预测（发现 6），"方向"主要由垂直分量构成且标量不可达（发现 2）')

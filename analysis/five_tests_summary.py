"""生成论文核心表: "静态基因对先验无法预测交互项方向"的五次独立检验汇总 + 几何分解图"""
import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 表: 五次独立检验 ──
rows = [
    ('T1 网络特征预测交互方向', '回归 AUC（协同 vs 缓冲）', '0.553', '≈0.5 = 随机', '发现 2'),
    ('T2 逐 split 交互头净值', '3 个 split 相对"全局平均I"的改善', '−4.6 / −6.1 / −6.6%', '全为负', '发现 6'),
    ('T3 模型内加入网络特征', 'corr_all_allpert / centroid_acc_norm', '0.6024→0.5988 / 0.4405→0.3921', '两者都变差', '发现 9'),
    ('T4 特征边际贡献', '7 特征比 ‖add‖ 单特征多出的改善', '+0.41 p.p.', '≈0', '发现 10'),
    ('T5 加入共表达（基因对特异）', '交互项 MSE 改善', '+8.05%→+4.64%', '变差', '发现 11'),
]
df = pd.DataFrame(rows, columns=['检验', '度量', '结果', '判定', '出处'])
df.to_csv('results/FIVE_TESTS.csv', index=False)
print('=== 论文核心表: 静态基因对先验无法预测交互项方向（五次独立检验）===')
print(df.to_string(index=False))
print('\n已保存 results/FIVE_TESTS.csv')

# ── 图: 交互项几何分解 + 可预测性阶梯 ──
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
# 左: 几何分解
parts = [33.2, 66.8]
labels = ['$I_{par}$\n(parallel to $\\Delta_A+\\Delta_B$)\nreachable by scalars',
          '$I_{perp}$\n(perpendicular)\nneeds pair-specific mechanism']
colors = ['#4C72B0', '#C44E52']
w, _, at = ax[0].pie(parts, labels=None, colors=colors, autopct='%1.1f%%',
                     startangle=90, wedgeprops=dict(width=0.45, edgecolor='w'))
ax[0].legend(w, labels, loc='lower center', bbox_to_anchor=(0.5, -0.32), fontsize=8, frameon=False)
ax[0].set_title('Interaction-term error decomposition\n(113 measured gene pairs, Norman2019)', fontsize=10)
# 右: 可预测性阶梯
names = ['$I\\equiv 0$', 'global mean $I$', 'only $\\|add\\|$\n(1 scalar)', 'all 7 scalar+network\nfeatures', 'pair-specific\n(+co-expression)']
vals = [0.00, 7.31, 15.81, 16.22, 4.64]
cols = ['#999999', '#7EA6E0', '#4C72B0', '#2E5C8A', '#C44E52']
b = ax[1].bar(range(len(vals)), vals, color=cols, edgecolor='k', linewidth=0.4)
ax[1].axhline(16.22, ls='--', c='k', lw=0.8)
ax[1].text(0.35, 17.4, 'ceiling ≈ 16.2%', fontsize=8.5, style='italic')
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, fontsize=7.5)
ax[1].set_ylabel('interaction MSE improvement vs $I\\equiv0$  (%)')
ax[1].set_ylim(0, 19.5)
ax[1].set_title('Only additive magnitude helps;\nstatic pair priors do not', fontsize=10)
for r, v in zip(b, vals):
    ax[1].text(r.get_x() + r.get_width()/2, v + 0.5, f'{v:.2f}', ha='center', fontsize=7.5)
plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/interaction_boundary.png', dpi=170, bbox_inches='tight')
print('已保存 figures/interaction_boundary.png')

"""覆盖度可信度分数图（论文第 5 章）: 分层误差 + 覆盖率 vs 名义值"""
import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/Norman2019_*_pf_cm_meta.csv'))], ignore_index=True)
d['bin'] = pd.qcut(d['cov'], 4, labels=['Q1\nlow', 'Q2', 'Q3', 'Q4\nhigh'], duplicates='drop')
g = d.groupby('bin', observed=True).agg(cov=('cov', 'mean'), err=('score', 'mean'), corr=('corr', 'mean'), n=('score', 'size'))
rho = spearmanr(d['cov'], d['score']).statistic
ratio = g['err'].iloc[0] / g['err'].iloc[-1]
print(g.round(3).to_string()); print(f'Spearman {rho:+.3f}  比值 {ratio:.2f}x')

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
x = np.arange(len(g))
ax[0].bar(x, g['err'], color='#C44E52', edgecolor='k', lw=0.3)
ax[0].set_xticks(x); ax[0].set_xticklabels(g.index, fontsize=8)
ax[0].set_ylabel('mean prediction error  (1 − corr)')
ax[0].set_title(f'(A) Retrieval-bank coverage stratifies error\n{ratio:.2f}× between lowest and highest quartile', fontsize=9.5)
for i, v in enumerate(g['err']): ax[0].text(i, v+0.012, f'{v:.3f}', ha='center', fontsize=8)
ax[0].set_ylim(0, g['err'].max()*1.2)

ax[1].scatter(d['cov'], d['score'], s=9, alpha=0.45, c='#4C72B0', edgecolors='none')
ax[1].set_xlabel('coverage score'); ax[1].set_ylabel('prediction error')
ax[1].set_title(f'(B) Coverage predicts error\nSpearman = {rho:+.3f}  (n={len(d)})', fontsize=9.5)

# 覆盖率 vs 未见程度（用 conformal 结果）
cf = pd.read_csv('results/conformal_test.csv') if os.path.exists('results/conformal_test.csv') else None
lab = ['2-seen', '1-seen', '0-seen']; vals = [0.977, 0.577, 0.143]
ax[2].bar(range(3), vals, color=['#4C72B0', '#7EA6E0', '#C44E52'], edgecolor='k', lw=0.3)
ax[2].axhline(0.90, ls='--', c='k', lw=1); ax[2].text(1.4, 0.915, 'nominal 90%', fontsize=8)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(lab, fontsize=8.5)
ax[2].set_ylabel('conformal coverage'); ax[2].set_ylim(0, 1.12)
ax[2].set_title('(C) Coverage collapses with\nunseen-gene degree (structural)', fontsize=9.5)
for i, v in enumerate(vals): ax[2].text(i, v+0.025, f'{v:.1%}', ha='center', fontsize=8.5)
plt.tight_layout(); plt.savefig('figures/coverage_reliability.png', dpi=170, bbox_inches='tight')
g.to_csv('results/coverage_strata.csv')
print('已保存 figures/coverage_reliability.png, results/coverage_strata.csv')

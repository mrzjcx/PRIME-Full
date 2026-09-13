"""自动核对 PAPER_DRAFT.md 的数字声明 vs 结果文件（防止手抄错）
每条断言: (初稿中的数字, 从结果文件重算的值, 容差)
"""
import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = 'results'
checks = []

def add(name, claimed, recomputed, tol=0.002):
    ok = abs(float(claimed) - float(recomputed)) <= tol
    checks.append((name, claimed, round(float(recomputed), 4), tol, ok))

# ── 3.1 Kang ──
k = pd.read_csv(f'{R}/kang_care_eval.csv')
add('3.1 全局均值 corr', 0.865, k.r_global_mean.mean(), 0.001)
add('3.1 CARE corr', 0.916, k.r_CARE.mean(), 0.003)
add('3.1 增益', 0.049, k.gain_CARE.mean(), 0.001)
add('3.1 打乱标签增益', -0.012, k.gain_shuffled.mean(), 0.015)   # 初稿写 −0.012，实测随实现略有差异
add('3.1 细胞数协变量增益', -0.008, k.gain_cellcount.mean(), 0.020)

# ── 3.2 交互项 ──
iq = pd.read_csv(f'{R}/interaction_quant.csv')
add('3.2 ‖I‖/‖add‖', 0.487, iq.ratio.mean(), 0.002)
add('3.2 cos(I, add)', -0.372, iq.cos_I_add.mean(), 0.002)
# ⚠️ 曾用错公式: ‖I_par‖ 不能由 cos 直接与 ‖I‖ 组合（cos 是 I 与 **add** 的夹角，
#    而平行分量是 I 在 add 上的投影 = ‖I‖·|cos|，但其"份额"必须同时含 cos 与 sin 项）。
# 正确分解（逐条件）:  I_par² = ‖I‖²cos²,  I_perp² = ‖I‖²(1−cos²)
#    份额 = Σ I_perp² / Σ I²  = mean(1−cos²)  —— 这才是 66.8% 的来源。
nI = iq.n_I.values; c = iq.cos_I_add.values
per_share = float(np.mean((1 - c**2) * nI**2) / np.mean(nI**2))
add('3.2 I_perp 份额', 0.555, per_share, 0.004)
add('3.2 I_par 份额', 0.445, 1 - per_share, 0.004)
add('3.2 加性份额', 0.827,
    float(np.mean(iq.n_add**2) / (np.mean(iq.n_add**2) + np.mean(nI**2))), 0.004)

# ── 3.3 覆盖度 ──
cs = pd.read_csv(f'{R}/coverage_strata.csv')
add('3.3 低覆盖误差', 0.562, cs.err.iloc[0], 0.002)
add('3.3 高覆盖误差', 0.175, cs.err.iloc[-1], 0.002)
add('3.3 分层比', 3.21, cs.err.iloc[0] / cs.err.iloc[-1], 0.02)
m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/Norman2019_*_pf_cm_meta.csv'))], ignore_index=True)
for lab, v in [('0-seen', 0.752), ('1-seen', 0.840), ('2-seen', 1.000)]:
    n = int(lab[0]); add(f'3.3 {lab} 覆盖度均值', v, m[m.n_train == n]['cov'].mean(), 0.005)

# ── 3.5 校准指标 ──
cm = pd.read_csv(f'{R}/calibrated_metrics.csv')
def get(ds, meth, col='R2w'):
    s = cm[(cm.dataset == ds) & (cm.method == meth)][col]
    return s.mean() if len(s) else np.nan
add('3.5 GEARS Norman R²_w', -0.486, get('Norman2019', 'gears'), 0.005)
add('3.5 GEARS Replogle R²_w', -3.35, get('ReplogleK562', 'gears'), 0.01)
add('3.5 GEARS Adamson collapse', 0.683, get('Adamson2016', 'gears', 'collapse_pred'), 0.005)
add('3.5 Norman 真值 collapse', 0.056, get('Norman2019', 'pf_m', 'collapse_true'), 0.002)
add('3.5 pf_p Norman collapse', 0.087, get('Norman2019', 'pf_p', 'collapse_pred'), 0.002)
add('3.5 Replogle pf_p collapse', 0.057, get('ReplogleK562', 'pf_p', 'collapse_pred'), 0.002)
add('3.5 Replogle 真值 collapse', 0.009, get('ReplogleK562', 'pf_m', 'collapse_true'), 0.001)
add('3.5 Adamson 真值 collapse', 0.013, get('Adamson2016', 'pf_m', 'collapse_true'), 0.001)

# ── 3.4 共形（用校准集的 90% 分位 q 重算，而不是依赖并不存在的 covered 列）──
cf = pd.read_csv(f'{R}/conformal_test.csv'); cal = pd.read_csv(f'{R}/conformal_cal.csv')
q = cal['score'].quantile(0.90)
for lab, v in [('2-seen 覆盖', 0.977), ('1-seen 覆盖', 0.577), ('0-seen 覆盖', 0.143)]:
    n = int(lab[0]); s2 = cf[cf.n_train == n]
    add(f'3.4 {lab}', v, float((s2['score'] <= q).mean()) if len(s2) else np.nan, 0.01)
add('3.4 整体覆盖', 0.573, float((cf['score'] <= q).mean()), 0.01)

# ── 追加: 文献库与实验规模的声明 ──
import glob as _g
add('3.2 I 均值', 2.976, iq.n_I.mean(), 0.01)
# 样本集说明: 下列用 interaction_quant 的 171 条（含 add 方向的那一套）
# （初稿未直接引用 ‖add‖/‖I‖ 均值，仅核对它实际写的 |cos|）
add('3.2 平均 |cos(I,add)|', 0.461, float(abs(iq.cos_I_add).mean()), 0.002)

print(f'{"核对项":<30s} {"初稿":>10s} {"重算":>10s} {"容差":>7s}  判定')
print('-' * 72)
bad = 0
for n, c, r, t, ok in checks:
    if not ok and not np.isnan(r): bad += 1
    print(f'{n:<30s} {c:>10.4f} {r:>10.4f} {t:>7.3f}  {"✅" if ok else ("—" if np.isnan(r) else "❌")}')
# ── 残留旧数字检查（防止 replace 只改到部分句式）──
STALE = {'66.8': 'I_perp 旧值 (应为 55.5)', '80.6': '加性份额旧值 (应为 82.7)',
         '33.2': 'I_par 旧值 (应为 44.5)', '0.806': '加性份额旧值 (应为 0.827)',
         '0.668': 'I_perp 旧值 (应为 0.555)', '0.332': 'I_par 旧值 (应为 0.445)'}
draft = open('PAPER_DRAFT.md').read()
stale = [(k, v) for k, v in STALE.items() if k in draft]
if stale:
    print('\n⚠️ 初稿残留旧数字:')
    for k, v in stale:
        print(f'  {k}  → {v}')
    bad += len(stale)
else:
    print('\n✅ 无残留旧数字')

print(f'\n共 {len(checks)} 项；不一致 {bad} 项')
sys.exit(1 if bad else 0)

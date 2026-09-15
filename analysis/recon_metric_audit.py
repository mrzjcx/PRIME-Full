"""口径审计（只读）: 核对 dual_metrics_all.csv 的记录值能否由当前代码 + 当前预测 CSV 复现。

结论（已实测, 2026-09-14）:
  · 基因轴一致: h5ad 的 pseudobulk gt 与 post-gt.csv 逐元素 max|Δ| = 4.4e-16
  · 记录值可被当前代码**精确复现**（AHR+KLF1 → 0.908451 / 0.860670；FOXF1+HOXB9 →
    0.851040 / 0.707240，与 dual_metrics_all.csv 完全一致）→ 该表未发现口径 bug。
  · 两列本就应当不同: Pearson 只对**标量**平移不变；ctrl_mean 与 O_pert 是**逐基因向量**，
    减不同向量得到不同相关系数（一度误判为 bug，此处更正留档）。
  · 仍需注意: pf_cm 只含 2-gene 条件（76/71/80），其余方法含 1-gene（117/107/117）
    → 跨方法比较必须按 (seed, condition) 取交集后再配对。

本脚本只做只读核对，不写任何结果文件（除 stdout）。
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prime.data.dataset import PertDataset  # noqa: E402

H5 = '/workspace/systema/data/norman2019/norman2019_0.h5ad'
DISPLAY = 'Norman2019'
PROBE = ['AHR+KLF1', 'FOXF1+HOXB9']


def pc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def show(tag, results_dir, ds, te, cols_gt, ctrl=None, pert=None):
    print(f'\n######## {tag}  (dir={results_dir}) ########')
    for c in PROBE:
        fp = os.path.join(results_dir, f'{DISPLAY}_0_pf_m_post-pred.csv')
        fg = os.path.join(results_dir, f'{DISPLAY}_0_pf_m_post-gt.csv')
        if not (os.path.exists(fp) and os.path.exists(fg)):
            print(f'  [skip] {c}: 缺文件')
            continue
        P = pd.read_csv(fp)
        G = pd.read_csv(fg)
        cols = [x for x in P.columns if x not in ('condition', 'n_train')]
        if c not in set(P.condition) or c not in set(G.condition):
            print(f'  [skip] {c}: 条件不在 CSV')
            continue
        p = P[P.condition == c][cols].values[0].astype(float)
        g_csv = G[G.condition == c][cols].values[0].astype(float)
        g_h5 = ds.adata.X[te & (ds.conditions == c)].mean(0)
        print(f'  --- {c} ---')
        print(f'    len(p)={len(p)} len(g_csv)={len(g_csv)} len(g_h5)={len(g_h5)} '
              f'n_hvg={ds.n_hvg} n_genes={ds.n_genes} extra={len(ds.extra_genes)}')
        if len(g_h5) == len(g_csv):
            print(f'    max|g_h5 - g_csv| = {np.max(np.abs(g_h5 - g_csv)):.3e}')
        print(f'    pearson(p, g_csv) = {pc(p, g_csv):.6f}   ← 未减参照（非指标）')
        print(f'    pearson(p, g_h5 ) = {pc(p, g_h5):.6f}')
        if ctrl is not None and pert is not None:
            print(f'    corr_all         = pc(p-ctrl, g-ctrl) = {pc(p - ctrl, g_h5 - ctrl):.6f}')
            print(f'    corr_all_allpert = pc(p-Opert,g-Opert)= {pc(p - pert, g_h5 - pert):.6f}')


def main():
    ds = PertDataset(H5, seed=0, device='cpu')
    te = ds.split_mask('test')
    print(f'基因轴: n_hvg={ds.n_hvg} n_genes={ds.n_genes} extra_genes={ds.extra_genes[:10]}')

    ctrl = ds.ctrl_mean('train')
    pert = ds.pert_centroid('train')
    show('当前 results/', os.path.join(ROOT, 'results'), ds, te, None, ctrl, pert)
    legacy = os.path.join(ROOT, 'results', '_legacy_prefix_fallback')
    if os.path.isdir(legacy):
        show('归档 _legacy_prefix_fallback/', legacy, ds, te, None, ctrl, pert)

    # ── 与 dual_metrics_all.csv 的记录值对比 ──
    dm = pd.read_csv(os.path.join(ROOT, 'results', 'dual_metrics_all.csv'))
    sub = dm[(dm.method == 'pf_m') & (dm.seed == 0) & (dm.condition.isin(PROBE))]
    print('\n######## dual_metrics_all.csv 记录值 ########')
    print(sub[['condition', 'corr_all', 'corr_all_allpert',
               'corr_20de', 'corr_20de_allpert']].to_string(index=False))

    # ── 数学恒等性检查（同一对向量，两种"参考"是否给同一 Pearson）──
    print('\n######## Pearson 平移不变性自检 ########')
    rng = np.random.RandomState(0)
    a, b = rng.randn(1000), rng.randn(1000)
    print(f'   pearson(a,b)={pc(a, b):.6f}  pearson(a-c,b-c)={pc(a - 3.7, b - 3.7):.6f}  (c 为标量→相等)')
    print('   注: Pearson 仅对标量平移不变；向量参照（ctrl_mean / O_pert）不等价，两列不同属正常')


if __name__ == '__main__':
    main()

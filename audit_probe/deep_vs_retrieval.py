"""深度学习通路 vs 检索通路: 优势在哪个维度？（0-seen 逐条件拆解）
  用 prime.data.dataset.PertDataset 保证 ctrl/pert 与官方口径一致。
  指标: corr_all_allpert(O_pert 参考) / 残差相关(扣通用分量) / 与通用分量余弦 / 幅度比
"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset

METHODS = ['pf_m', 'pf_p', 'v33', 'v31', 'gears', 'additive', 'scgpt_ft']
DS = {'Norman2019': ('/workspace/systema/data/norman2019/norman2019_{s}.h5ad', [0, 1, 2]),
      'ReplogleK562': ('/workspace/systema/data/replogle_k562/reploglek562_{s}.h5ad', [0]),
      'Adamson2016': ('/workspace/systema/data/adamson2016/adamson2016_{s}.h5ad', [0, 1, 2])}
rows = []
for disp, (path, seeds) in DS.items():
    for s in seeds:
        ds = PertDataset(path.format(s=s), seed=s, device='cpu')
        ctrl, pert = ds.ctrl_mean('train'), ds.pert_centroid('train')
        u = pert - ctrl; u = u / (np.linalg.norm(u) + 1e-12)      # 通用响应方向
        te = ds.split_mask('test')
        trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
        cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        zero = [c for c in cs if len([g for g in c.split('+') if g != 'ctrl']) == 2
                and not any(f'{g}+ctrl' in trc or f'ctrl+{g}' in trc for g in c.split('+') if g != 'ctrl')]
        if not zero: continue
        G = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in zero}
        for meth in METHODS:
            f = f'results/{disp}_{s}_{meth}_post-pred.csv'
            if not os.path.exists(f): continue
            P = pd.read_csv(f)
            cols = [c for c in P.columns if c not in ('condition', 'n_train')]
            pmap = {c: P[cols].values[i] for i, c in enumerate(P['condition'].values)}
            if not all(c in pmap for c in zero): continue
            ra, rr, cg, am = [], [], [], []
            for c in zero:
                g, p = G[c], pmap[c]
                dt, dp = g - ctrl, p - ctrl
                if np.std(dt - pert) < 1e-9 or np.std(dp - pert) < 1e-9: continue
                ra.append(pearsonr(dp - pert, dt - pert)[0])
                am.append(np.linalg.norm(dp) / max(np.linalg.norm(dt), 1e-12))
                cg.append(float((dp / (np.linalg.norm(dp) + 1e-12)) @ u))
                dtr = dt - (dt @ u) * u; dpr = dp - (dp @ u) * u
                if np.std(dtr) > 1e-9 and np.std(dpr) > 1e-9:
                    rr.append(pearsonr(dpr, dtr)[0])
            if not ra: continue
            rows.append(dict(dataset=disp, seed=s, method=meth, n=len(ra),
                             corr_all_allpert=np.mean(ra), resid_corr=np.mean(rr) if rr else np.nan,
                             cos_to_common=np.mean(cg), amp_ratio=np.mean(am)))
        print(f'{disp} s{s} done ({len(zero)} 个 0-seen)', flush=True)
df = pd.DataFrame(rows); df.to_csv('results/deep_vs_retrieval.csv', index=False)
print('\n===== 0-seen 拆解（跨 seed 平均）=====')
for disp in df.dataset.unique():
    sub = df[df.dataset == disp]
    t = sub.groupby('method')[['corr_all_allpert', 'resid_corr', 'cos_to_common', 'amp_ratio']].mean().round(4)
    t['n'] = sub.groupby('method').n.sum()
    print(f'--- {disp} ---'); print(t.to_string()); print()

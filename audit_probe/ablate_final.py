"""PRIME-F-P 最终结构消融：逐个组件拆掉，测对 0-seen / 整体 / 质心判别的影响。
口径: 官方 Systema（O_pert 参考）+ 我们新增的质心判别，3 seed。
"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset
from experiments.retrieval_model import RetrievalModel

VARIANTS = [
    ('full',        dict(use_ridge=True,  use_int=True,  calib=1, w_knn=0.85)),
    ('no_calib',    dict(use_ridge=True,  use_int=True,  calib=0, w_knn=0.85)),
    ('no_inter',    dict(use_ridge=True,  use_int=False, calib=1, w_knn=0.85)),
    ('no_ridge',    dict(use_ridge=False, use_int=True,  calib=1, w_knn=0.85)),
    ('minimal',     dict(use_ridge=False, use_int=False, calib=1, w_knn=0.85)),
    ('w_knn=1.0',   dict(use_ridge=True,  use_int=True,  calib=1, w_knn=1.00)),
    ('w_knn=0.5',   dict(use_ridge=True,  use_int=True,  calib=1, w_knn=0.50)),
    ('knn=8',       dict(use_ridge=True,  use_int=True,  calib=1, w_knn=0.85, k=8)),
]
EMB = 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5'
DS = {'norman2019': (lambda s: f'/workspace/systema/data/norman2019/norman2019_{s}.h5ad', 'disc'),
      'reploglek562': (lambda s: f'/workspace/systema/data/replogle_k562/reploglek562_{s}.h5ad', 'disc')}
rows = []
for name, (pathfn, kind) in DS.items():
    seeds = [0, 1, 2] if name == 'norman2019' else [0]
    for seed in seeds:
        ds = PertDataset(pathfn(seed), seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
        te = ds.split_mask('test')
        trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
        cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
        G = {c: ds.adata.X[te & (ds.conditions == c)].mean(0) for c in cs}
        for vname, kw in VARIANTS:
            m = RetrievalModel(ds, EMB, **kw)
            preds = {c: m.predict_condition(ds._parse(c)) for c in cs}
            # 质心判别
            P = np.stack([preds[c] for c in cs])
            gt = np.stack([G[c] for c in cs])
            acc = np.mean([int((np.linalg.norm(P - gt[i], axis=1) < np.linalg.norm(P[i] - gt[i])).sum() == 0)
                           for i in range(len(cs))])
            recs = []
            for c in cs:
                gs = [g for g in c.split('+') if g != 'ctrl']
                n = sum(1 for x in gs if f'{x}+ctrl' in trc or f'ctrl+{x}' in trc)
                a, b = preds[c] - pert, G[c] - pert
                r = pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0
                recs.append((n, r))
            r = np.array([x[1] for x in recs]); n = np.array([x[0] for x in recs])
            rows.append(dict(dataset=name, seed=seed, variant=vname,
                             two_gene_all=r.mean(), zero_seen=r[n == 0].mean() if (n == 0).any() else np.nan,
                             one_seen=r[n == 1].mean() if (n == 1).any() else np.nan,
                             two_seen=r[n == 2].mean() if (n == 2).any() else np.nan,
                             centroid_acc=acc, n_cond=len(cs)))
            print(f'{name} s{seed} {vname:10s} all={r.mean():.4f} 0seen={rows[-1]["zero_seen"]:.4f} '
                  f'cacc={acc:.3f}', flush=True)
df = pd.DataFrame(rows)
df.to_csv('results/pfp_ablation_final.csv', index=False)
print('\n===== 汇总（跨 seed 平均）=====')
for name in DS:
    sub = df[df.dataset == name]
    t = sub.groupby('variant')[['two_gene_all', 'zero_seen', 'one_seen', 'two_seen', 'centroid_acc']].mean().round(4)
    print(f'--- {name} ---'); print(t.to_string())

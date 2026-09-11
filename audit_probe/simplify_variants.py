"""生成"简化候选"模型的预测 + 双指标，用于选出综合最优的最简结构。"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from prime.data.dataset import PertDataset
from experiments.retrieval_model import RetrievalModel

EMB = 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5'
SETS = {
 'norman2019': (lambda s: f'/workspace/systema/data/norman2019/norman2019_{s}.h5ad', 'Norman2019', [0,1,2]),
 'reploglek562': (lambda s: f'/workspace/systema/data/replogle_k562/reploglek562_{s}.h5ad', 'ReplogleK562', [0]),
 'adamson2016': (lambda s: f'/workspace/systema/data/adamson2016/adamson2016_{s}.h5ad', 'Adamson2016', [0,1,2]),
 'replogle_rpe1': (lambda s: f'data_new/replogle_rpe1/replogle_rpe1_{s}.h5ad', 'ReplogleRPE1', [0,1,2]),
}
VARIANTS = {
  'sA_knn_only':  dict(use_ridge=False, use_int=False, calib=1, w_knn=1.00),
  'sB_knn_ridge': dict(use_ridge=True,  use_int=False, calib=1, w_knn=0.85),
  'sC_knn_only_calib': dict(use_ridge=False, use_int=False, calib=1, w_knn=0.85),
}
for dsname,(fn,disp,seeds) in SETS.items():
    for seed in seeds:
        ds = PertDataset(fn(seed), seed=seed, device='cpu')
        for vname,kw in VARIANTS.items():
            m = RetrievalModel(ds, EMB, **kw)
            trc = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
            te = ds.split_mask('test')
            cs = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
            rows_p, rows_g = [], []
            for c in cs:
                gs = [g for g in c.split('+') if g != 'ctrl']
                n = sum(1 for x in gs if f'{x}+ctrl' in trc or f'ctrl+{x}' in trc)
                rows_p.append([c, n] + m.predict_condition(ds._parse(c)).tolist())
                rows_g.append([c, n] + ds.adata.X[te & (ds.conditions == c)].mean(0).tolist())
            cols = ['condition', 'n_train'] + list(ds.gene_names)
            pd.DataFrame(rows_p, columns=cols).to_csv(f'results/{disp}_{seed}_{vname}_post-pred.csv', index=False)
            pd.DataFrame(rows_g, columns=cols).to_csv(f'results/{disp}_{seed}_{vname}_post-gt.csv', index=False)
        print(f'{disp} seed{seed} done', flush=True)

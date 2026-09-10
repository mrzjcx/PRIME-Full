"""多 checkpoint 集成预测：对同一配置的多个训练结果（不同 torch seed/复跑）平均预测。

用法: python experiments/ensemble_predict.py \
    --dataset norman2019 --seed 0 --method prime_f \
    --ckpts checkpoints/A.pt checkpoints/B.pt checkpoints/C.pt \
    --out-method prime_f_ens
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prime.train import DATASET_MAP, load_graphs, seen_count
from prime.data.dataset import PertDataset
from prime.model.prime_f import PRIMEF
from prime.config import OUT_DIR, DATA_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='norman2019')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--method', default='prime_f')
ap.add_argument('--out-method', default='prime_f_ens')
ap.add_argument('--ckpts', nargs='+', required=True)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--data-dir', default=DATA_DIR)
args = ap.parse_args()

subdir, display = DATASET_MAP[args.dataset]
h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset}_{args.seed}.h5ad')
if not os.path.exists(h5ad):
    h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset.lower()}_{args.seed}.h5ad')
ds = PertDataset(h5ad, seed=args.seed, device=args.device)
_graph_args = argparse.Namespace(ppi_cutoff=400, rebuild_graphs=False,
                                 coexpr_threshold=0.4, coexpr_k=20, use_go=True)
co_ei, co_ew, ppi_ei, ppi_ew, go_ei, n_terms, go_membership = load_graphs(
    ds, args.seed, _graph_args)
topk, has_single, _ = ds.single_gene_stats(k_sparse=100)

test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')]) if c != 'ctrl']
train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]))
ctrl_mean = ds.ctrl_mean('train')
ctrl_x = torch.tensor(ctrl_mean, dtype=torch.float32, device=args.device)

preds_sum = {c: np.zeros(ds.n_hvg, dtype=np.float64) for c in test_conds}
for ck in args.ckpts:
    model = PRIMEF(num_genes=ds.n_genes, hidden=64,
                   coexpr_ei=co_ei, coexpr_ew=co_ew,
                   ppi_ei=ppi_ei, ppi_ew=ppi_ew,
                   go_ei=go_ei, n_go_terms=n_terms,
                   topk=topk, has_single_gene_data=has_single, k_sparse=100,
                   num_output=ds.n_hvg,
                   lambda_ppi=0.2, lambda_go=0.2, lambda_d=0.5).to(args.device)
    model.load_state_dict(torch.load(ck, map_location=args.device), strict=False)
    model.eval()
    with torch.no_grad():
        for c in tqdm(test_conds, desc=os.path.basename(ck), leave=False):
            preds_sum[c] += model.predict_condition(ctrl_x, ds._parse(c)).cpu().numpy()
    print(f'  loaded {os.path.basename(ck)}')
n_models = len(args.ckpts)

cols = ['condition', 'n_train'] + list(ds.gene_names)
rows_p, rows_g = [], []
for c in test_conds:
    ntr = seen_count(ds, c, train_conds)
    rows_p.append([c, ntr] + (preds_sum[c] / n_models).tolist())
    m = (ds.split == 'test') & (ds.conditions == c)
    rows_g.append([c, ntr] + ds.adata.X[m].mean(axis=0).tolist())
pd.DataFrame(rows_p, columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.out_method}_post-pred.csv'), index=False)
pd.DataFrame(rows_g, columns=cols).to_csv(
    os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.out_method}_post-gt.csv'), index=False)
print(f'完成: {display}_{args.seed}_{args.out_method} ({n_models} 模型集成)')

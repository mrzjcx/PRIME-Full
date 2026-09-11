"""审计: 集成成员 ckpt 是否可复现其记录的内联指标（决定 CSV/结论的可追溯性）。"""
import os, sys, glob, warnings, argparse, numpy as np, torch
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from prime.data.dataset import PertDataset
from prime.model.prime_f import PRIMEF
from prime.train import load_graphs, seen_count
from prime.config import DATA_DIR
import argparse as ap_

def arch_of(sd):
    ks = set(sd.keys())
    return dict(
        retrieval=any(k.startswith('ret_q') for k in ks),
        resp_head=any(k.startswith('resp_head') for k in ks),
        per_gene_decode=('dec_w' in ks),
        aux_response=any(k.startswith('aux_head') for k in ks),
        attn_diff=any(k.startswith('pert_ppi_layers.0.att') for k in ks),
        mask=('mask_emb' in ks),
        num_pert_ppi_layers=len({k.split('.')[1] for k in ks if k.startswith('pert_ppi_layers.')}),
        has_go=any(k.startswith('go_term_emb') for k in ks),
        has_coexpr=('coexpr_ei' in ks),
        has_ppi=('ppi_ei' in ks),
    )

def main():
    a = ap_.ArgumentParser(); a.add_argument('--seed', type=int, default=0)
    a.add_argument('--ckpts', nargs='+', required=True)
    a.add_argument('--dev', default='cpu')
    args = a.parse_args()
    ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_{args.seed}.h5ad', seed=args.seed, device=args.dev)
    ga = ap_.Namespace(ppi_cutoff=400, rebuild_graphs=False, coexpr_threshold=0.4, coexpr_k=20, use_go=True)
    co_ei, co_ew, ppi_ei, ppi_ew, go_ei, n_terms, go_mem = load_graphs(ds, args.seed, ga)
    topk, has_single, delta = ds.single_gene_stats(k_sparse=100)
    ctrl = ds.ctrl_mean('train'); pert = ds.pert_centroid('train')
    tr = ds.split_mask('train'); te = ds.split_mask('test')
    trc = set(np.unique(ds.conditions[tr]).tolist())
    test_conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
    from scipy.stats import pearsonr
    ctrl_x = torch.tensor(ctrl, dtype=torch.float32)
    for ck in args.ckpts:
        sd = torch.load(ck, map_location='cpu')
        sd = sd.get('model', sd)
        A = arch_of(sd)
        m = PRIMEF(num_genes=ds.n_genes, hidden=64,
                   coexpr_ei=co_ei if A['has_coexpr'] else None,
                   coexpr_ew=co_ew if A['has_coexpr'] else None,
                   ppi_ei=ppi_ei if A['has_ppi'] else None,
                   ppi_ew=ppi_ew if A['has_ppi'] else None,
                   go_ei=go_ei if A['has_go'] else None, n_go_terms=n_terms if A['has_go'] else 0,
                   topk=topk, has_single_gene_data=has_single, k_sparse=100,
                   num_output=ds.n_hvg, num_pert_ppi_layers=A['num_pert_ppi_layers'],
                   retrieval=A['retrieval'], resp_head=A['resp_head'],
                   per_gene_decode=A['per_gene_decode'], aux_response=A['aux_response'],
                   attn_diff=A['attn_diff'], mask_train=A['mask'])
        if A['retrieval']:
            m.set_delta_bank(np.nan_to_num(delta, nan=0.).astype(np.float32), has_single)
        miss, unexpected = m.load_state_dict(sd, strict=False)
        rs, ntr_ = [], []
        for c in test_conds:
            with torch.no_grad():
                p = m.predict_condition(ctrl_x, ds._parse(c)).numpy()
            mm = te & (ds.conditions == c); g = ds.adata.X[mm].mean(0)
            if np.std(p - pert) > 1e-9 and np.std(g - pert) > 1e-9:
                rs.append(pearsonr(p - pert, g - pert)[0]); ntr_.append(seen_count(ds, c, trc))
        rs = np.array(rs); ntr_ = np.array(ntr_)
        two = ntr_ >= 0
        print(f'{os.path.basename(ck)}: arch={ {k:v for k,v in A.items() if v not in (False,0)} } '
              f'missing={len(miss)} unexpected={len(unexpected)}', flush=True)
        print(f'    recomputed 2-gene all corr_all_allpert = {rs.mean():.4f}  (0-seen={rs[ntr_==0].mean():.4f})', flush=True)

main()

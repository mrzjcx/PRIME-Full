"""按场景加权融合两个预测（Δ 空间）: Δ = w·Δ_A + (1-w)·Δ_B"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.stats import pearsonr
from prime.config import OUT_DIR

def load(tag, seed, display='Norman2019'):
    p = pd.read_csv(os.path.join(OUT_DIR, f'{display}_{seed}_{tag}_post-pred.csv'), index_col=0)
    g = pd.read_csv(os.path.join(OUT_DIR, f'{display}_{seed}_{tag}_post-gt.csv'), index_col=0)
    return p, g

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag-a', default='v26'); ap.add_argument('--tag-b', default='prime_f_ens')
    ap.add_argument('--out-tag', default='v27'); ap.add_argument('--seeds', nargs='+', type=int, default=[0,1,2])
    ap.add_argument('--w', type=float, default=0.5)
    args = ap.parse_args()
    for seed in args.seeds:
        pa, ga = load(args.tag_a, seed)   # index = condition
        pb, gb = load(args.tag_b, seed)
        cols = [c for c in pa.columns if c != 'n_train']
        pred = args.w * pa[cols].values + (1 - args.w) * pb[cols].values
        ntr = pa['n_train'].values
        conds = list(pa.index)
        out = pd.DataFrame(pred, columns=cols)
        out.insert(0, 'n_train', ntr)
        out.insert(0, 'condition', conds)
        out.to_csv(os.path.join(OUT_DIR, f'Norman2019_{seed}_{args.out_tag}_post-pred.csv'), index=False)
        gt = ga[cols].copy()
        gt.insert(0, 'n_train', ga['n_train'].values)
        gt.insert(0, 'condition', list(ga.index))
        gt.to_csv(os.path.join(OUT_DIR, f'Norman2019_{seed}_{args.out_tag}_post-gt.csv'), index=False)
        print(f'seed{seed} 融合完成 (w={args.w}), {len(out)} 条件')

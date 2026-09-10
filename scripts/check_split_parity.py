"""校验自研 simulation split 与已保存 split 文件的一致性（只读对照）。

用法: python scripts/check_split_parity.py
"""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from prime.data.splitter import make_splits
from prime.data.dataset import PertDataset

SPLIT_DIR = '/workspace/systema/data/norman2019/norman/splits'


def main():
    ds = PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad',
                     seed=0, device='cpu')
    conds = np.unique(ds.conditions).tolist()
    print(f'条件数(含ctrl): {len(conds)}', flush=True)
    for seed in (0, 1, 2):
        ours, ours_sub = make_splits(conds, train_gene_set_size=0.75,
                                     combo_seen2_train_frac=0.75, seed=seed)
        ref_path = os.path.join(SPLIT_DIR, f'norman_simulation_{seed}_0.75.pkl')
        sub_path = ref_path[:-4] + '_subgroup.pkl'
        with open(ref_path, 'rb') as f:
            ref = pickle.load(f)
        with open(sub_path, 'rb') as f:
            sub = pickle.load(f)
        ok = True
        for k in ('train', 'val', 'test'):
            a, b = set(ours[k]), set(ref[k])
            if a != b:
                ok = False
                print(f'  seed {seed} {k}: only-ours={sorted(a - b)[:5]} '
                      f'only-ref={sorted(b - a)[:5]}', flush=True)
        for k in ('combo_seen0', 'combo_seen1', 'combo_seen2', 'unseen_single'):
            a = set(ours_sub['test_subgroup'][k])
            b = set(sub['test_subgroup'][k])
            if a != b:
                ok = False
                print(f'  seed {seed} subgroup {k}: only-ours={len(a - b)} '
                      f'only-ref={len(b - a)}', flush=True)
        print(f'seed {seed}: {"OK 完全一致" if ok else "FAIL 存在差异"}', flush=True)


if __name__ == '__main__':
    main()

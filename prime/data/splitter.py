"""独立实现的 simulation split 协议（与已保存的 split 文件可做一致性校验）。

协议描述（通用、可发表）：从扰动条件集合出发
  1. 取全部扰动基因，随机抽取 75% 作为训练基因集合（其余为 OOD 基因）；
  2. 单基因条件按其基因归属划分；
  3. 组合条件：恰含 1 个训练基因 → seen1(测试)；两基因均在训练集 → 随机保留
     75% 训练、25% 作 seen2(测试)；恰含 0 个训练基因 → seen0(测试)；
  4. 训练集合再以 90%/10% 随机划分为 train/val。

仅依赖 numpy 与纯 Python，不依赖任何外部框架代码。
"""
import numpy as np


def _genes_of(pert):
    return [g for g in pert.split('+') if g != 'ctrl']


def unique_pert_genes(pert_list):
    genes = []
    for p in pert_list:
        genes.extend(_genes_of(p))
    return np.unique(genes)


def simulation_split(pert_list, train_gene_set_size=0.75,
                     combo_seen2_train_frac=0.75, seed=0,
                     test_set_perts=None, only_test_set_perts=False):
    """返回 (train, test, subgroup)。

    pert_list: 条件列表（不含 ctrl 本身）
    subgroup: {'combo_seen0','combo_seen1','combo_seen2','unseen_single'}
    """
    pert_list = [p for p in pert_list if p != 'ctrl']
    genes = unique_pert_genes(pert_list)
    rng = np.random.RandomState(seed)

    if only_test_set_perts and test_set_perts is not None:
        ood_genes = np.array(test_set_perts)
        train_genes = np.setdiff1d(genes, ood_genes)
    else:
        train_genes = rng.choice(genes, int(len(genes) * train_gene_set_size),
                                 replace=False)
        if test_set_perts is not None:
            test_set_perts = np.array(test_set_perts)
            overlap = np.intersect1d(train_genes, test_set_perts)
            train_genes = train_genes[~np.isin(train_genes, test_set_perts)]
            rest = np.setdiff1d(genes, np.union1d(train_genes, test_set_perts))
            train_genes = np.concatenate(
                [train_genes, rng.choice(rest, len(overlap), replace=False)])
        ood_genes = np.setdiff1d(genes, train_genes)

    train_set = set(train_genes.tolist())
    singles = [p for p in pert_list if 'ctrl' in p]
    combos = [p for p in pert_list if 'ctrl' not in p]

    train = [p for p in singles if _genes_of(p)[0] in train_set]
    combo_in = [p for p in combos
                if sum(g in train_set for g in _genes_of(p)) >= 1]
    combo_seen1 = [p for p in combo_in
                   if sum(g in train_set for g in _genes_of(p)) == 1]
    combo_rest = np.setdiff1d(np.array(combo_in), np.array(combo_seen1))

    rng2 = np.random.RandomState(seed)
    n_train = int(len(combo_rest) * combo_seen2_train_frac)
    if len(combo_rest):
        combo_train = list(rng2.choice(combo_rest, n_train, replace=False))
    else:
        combo_train = []
    combo_seen2 = [p for p in combo_rest if p not in combo_train]
    train.extend(combo_train)

    unseen_single = [p for p in singles if _genes_of(p)[0] not in train_set]
    combo_ood = [p for p in combos
                 if sum(g not in train_set for g in _genes_of(p)) >= 1]
    combo_seen0 = [p for p in combo_ood
                   if sum(g in train_set for g in _genes_of(p)) == 0]

    test = list(combo_seen1) + list(combo_seen2) + list(unseen_single) + list(combo_seen0)
    assert len(combo_seen1) + len(combo_seen0) + len(unseen_single) \
        + len(train) + len(combo_seen2) == len(pert_list)

    subgroup = {'combo_seen0': combo_seen0, 'combo_seen1': combo_seen1,
                'combo_seen2': combo_seen2, 'unseen_single': unseen_single}
    return train, test, subgroup


def make_splits(pert_list, train_gene_set_size=0.75,
                combo_seen2_train_frac=0.75, seed=0):
    """返回 set2conditions 字典（train/val/test，train 含 ctrl）。"""
    train, test, test_subgroup = simulation_split(
        pert_list, train_gene_set_size, combo_seen2_train_frac, seed)
    train, val, val_subgroup = simulation_split(train, 0.9, 0.9, seed)
    train.append('ctrl')
    return {'train': train, 'val': val, 'test': test}, \
        {'test_subgroup': test_subgroup, 'val_subgroup': val_subgroup}

"""新切分生成器（0-seen / 1-gene 功效增强版），带泄漏断言。

动机（analysis/split_audit.py 实测）：
  现有 Systema simulation split 下 Norman2019 每 seed 的 0-seen 仅 12–16 条、2-seen 13–15 条，
  统计功效极低（配对检验几乎不可能显著）。
  贪心选择"留出基因集"可把 0-seen 提到 **68 条（留出 25% 基因）**，同时**不缩小响应库**
  （仍是 76 个已测单基因条件）。

设计原则：
  1. **不覆盖**原 Systema split —— 新切分写入独立 JSON，原主表口径完全不动（可比性优先）
  2. 只用 obs（条件名），不读表达矩阵 → 秒级、无副作用
  3. 任何切分都必须通过内置泄漏断言后才落盘

用法:
  python3 -u analysis/make_split_v2.py --dataset norman2019 --seeds 0 1 2 --holdout 0.25
  python3 -u analysis/make_split_v2.py --dataset dixitcombo --seeds 0 --holdout 0.30
"""
import argparse
import json
import os
import sys
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = '/workspace/systema/data'
PATHS = {
    'norman2019': f'{DATA}/norman2019/norman2019_{{seed}}.h5ad',
    'dixitcombo': f'{DATA}/DixitCombo/dixit_combo_{{seed}}.h5ad',
}
OUTDIR = os.path.join(ROOT, 'prime', 'data', 'splits')


def read_conds(path):
    import anndata
    ad = anndata.read_h5ad(path, backed='r')
    obs = ad.obs.copy()
    conds = sorted(set(obs['condition'].astype(str)))
    n_cells = ad.shape[0]
    ad.file.close()
    # 每个条件的细胞数（用于与 PertDataset.single_gene_stats 的 min_cells 口径对齐）
    vc = obs['condition'].astype(str).value_counts().to_dict()
    return conds, n_cells, vc


def split_conditions(conds):
    singles, combos = [], []
    for c in conds:
        if c == 'ctrl':
            continue
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 1:
            singles.append((c, gs[0]))
        elif len(gs) == 2:
            combos.append((c, tuple(sorted(gs))))
    return singles, combos


def greedy_holdout(genes, combos, n_holdout, trials=12, seed=0, degree_cap=None,
                   lam1=0.0, lam_single=0.0):
    """贪心选留出基因，最大化"两基因都在留出集内"的实测组合数。

    degree_cap: 若给定，则单基因组合度超过该值的候选在贪心中降权（避免只挑超级 hub）。
    """
    genes = list(genes)
    adj = {g: set() for g in genes}
    for _, (a, b) in combos:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    all_genes = set(genes)
    best = (None, -1e9)
    for t in range(trials):
        rng = np.random.RandomState(seed * 1000 + t)
        held, held_set = [], set()
        cand = list(rng.permutation(genes))
        while len(held) < n_holdout and cand:
            best_g, best_score = None, -1e9
            for g in cand:
                if degree_cap is not None and len(held) > 0 and len(adj[g]) > degree_cap:
                    continue
                # 0-seen 增益：与已留出基因形成的组合
                gain0 = sum(1 for nb in adj[g] if nb in held_set)
                # 1-seen 增益：与"将留在训练集"的基因形成的组合（近似用全部基因数）
                gain1 = sum(1 for nb in adj[g] if nb not in held_set)
                score = gain0 + lam1 * gain1 + lam_single + 1e-3 * rng.rand()
                if score > best_score:
                    best_score, best_g = score, g
            if best_g is None:                      # degree_cap 过滤后无候选
                best_g = max(cand, key=lambda g: len(adj[g]))
            held.append(best_g)
            held_set.add(best_g)
            cand.remove(best_g)
        cnt = sum(1 for _, (a, b) in combos if a in held_set and b in held_set)
        if cnt > best[1]:
            best = (set(held), cnt)
    return best[0]


def build_split(conds, holdout=0.25, seed=0, combo_train_frac=0.75,
                val_frac=0.1, degree_cap=None, lam1=0.0,
                n_cells_of=None, min_cells=5):
    n_cells_of = n_cells_of or {}
    singles, combos = split_conditions(conds)
    # 只把"单基因条件细胞数 >= min_cells"的基因视为可扰动基因，
    # 否则它会进 seen 集合却进不了响应库 → 切分与银行口径不一致
    usable = [g for _, g in singles
              if sum(n_cells_of.get(c, 0) for c, gg in singles if gg == g) >= min_cells]
    genes = sorted(set(usable))
    n_hold = int(round(len(genes) * holdout))
    held = greedy_holdout(genes, combos, n_hold, seed=seed, degree_cap=degree_cap, lam1=lam1)
    seen = set(genes) - held

    singles = [(c, g) for c, g in singles if g in set(genes)]
    test_single = [c for c, g in singles if g in held]
    train_single = [c for c, g in singles if g in seen]
    c0 = [c for c, (a, b) in combos if a in held and b in held]
    c1 = [c for c, (a, b) in combos if (a in seen) != (b in seen)]
    c2 = [c for c, (a, b) in combos if a in seen and b in seen]
    rng = np.random.RandomState(seed + 7)
    c2 = list(rng.permutation(c2))
    n_tr = int(round(len(c2) * combo_train_frac))
    c2_train, c2_test = c2[:n_tr], c2[n_tr:]

    # val 从训练条件里分层抽取（10% 单基因 + 10% 组合）
    tr_c = list(rng.permutation(c2_train))
    # val 的单基因条件只从"有 >=2 个单基因条件"的基因里抽，
    # 保证抽走后该基因仍有单基因条件留在 train → 响应库与 seen 集合一致
    n_single_of = Counter(g for _, g in singles)
    multi = {g for g in seen if n_single_of.get(g, 0) >= 2}
    pool = [c for c, g in singles if g in multi]
    tr_s_pool = list(rng.permutation(pool))
    n_vs, n_vc = max(int(round(len(tr_s_pool) * val_frac)), 1), max(int(round(len(tr_c) * val_frac)), 1)
    val = tr_s_pool[:n_vs] + tr_c[:n_vc]
    val_set = set(val)
    train = [c for c in train_single if c not in val_set] + tr_c[n_vc:] + ['ctrl']
    test = test_single + c0 + c1 + c2_test

    # ── 泄漏断言 ──
    tr_genes = {g for c in train for g in c.split('+') if g != 'ctrl'}
    assert not (set(train) & set(test)), 'train/test 条件重叠'
    assert not (set(val) & set(test)), 'val/test 条件重叠'
    assert not (set(train) & set(val)), 'train/val 条件重叠'
    for c in c0:
        gs = [g for g in c.split('+') if g != 'ctrl']
        assert all(g not in tr_genes for g in gs), f'0-seen 条件 {c} 的基因出现在训练集'
    for c in test_single:
        g = [g for g in c.split('+') if g != 'ctrl'][0]
        assert g not in tr_genes, f'未见单基因 {c} 出现在训练集'
    assert len(set(train) | set(val) | set(test)) == len([c for c in conds if c != 'ctrl']) + 1, \
        '条件未被完整划分（含 ctrl）'

    n_bank = len({g for c in train if c != 'ctrl'
                  for g in c.split('+') if g != 'ctrl'})
    return dict(train=train, val=val, test=test,
                subgroups=dict(unseen_single=test_single, combo_seen0=c0,
                               combo_seen1=c1, combo_seen2=c2_test),
                held_genes=sorted(held), seen_genes=sorted(seen),
                counts=dict(n_train=len(train) - 1, n_val=len(val), n_test=len(test),
                            n_0seen=len(c0), n_1seen=len(c1), n_2seen=len(c2_test),
                            n_unseen_single=len(test_single), n_bank_genes=len(seen),
                            n_train_combo=len(tr_c) - n_vc,
                            n_train_single=len([c for c in train_single if c not in val_set]),
                            n_seen_genes_with_data=n_bank))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--holdout', type=float, default=0.25)
    ap.add_argument('--degree-cap', type=int, default=None)
    ap.add_argument('--lam1', type=float, default=0.0,
                    help='1-seen 增益权重（0=纯 max0-seen；0.5~1.0=平衡）')
    ap.add_argument('--tag', default='v2')
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    for seed in args.seeds:
        path = PATHS[args.dataset].format(seed=seed)
        if not os.path.exists(path):
            print(f'[skip] 缺 {path}')
            continue
        conds, n_cells, vc = read_conds(path)
        sp = build_split(conds, holdout=args.holdout, seed=seed,
                         degree_cap=args.degree_cap, lam1=args.lam1, n_cells_of=vc)
        rec = dict(dataset=args.dataset, seed=seed, holdout=args.holdout,
                   degree_cap=args.degree_cap, lam1=args.lam1, n_cells=n_cells, **sp)
        fn = os.path.join(OUTDIR, f'{args.dataset}_seed{seed}_{args.tag}.json')
        with open(fn, 'w') as f:
            json.dump(rec, f, ensure_ascii=False)
        c = sp['counts']
        print(f'\n=== {args.dataset} seed{seed} holdout={args.holdout} → {os.path.basename(fn)} ===')
        print(f'  训练 {c["n_train"]}（单基因 {c["n_train_single"]} + 组合 {c["n_train_combo"]}）'
              f' | val {c["n_val"]} | 测试 {c["n_test"]}')
        print(f'  测试分层: 0-seen {c["n_0seen"]}, 1-seen {c["n_1seen"]}, 2-seen {c["n_2seen"]}, '
              f'未见单基因 {c["n_unseen_single"]}')
        print(f'  响应库基因 {c["n_bank_genes"]}（留出 {len(sp["held_genes"])}）')
        print(f'  泄漏断言: 全部通过 ✅')


if __name__ == '__main__':
    main()

"""切分审计与新切分设计（只读 obs，秒级）。

问题：现有 Systema simulation split（train_gene_set_size=0.75）下，
      Norman2019 每个 seed 的 0-seen 只有 12–16 条、2-seen 只有 13–15 条 → 统计功效极低。

本脚本：
  1) 审计各数据集的扰动结构（单基因 / 双基因组合 / 基因数 / 组合图）
  2) 复现现有 split 的分层计数
  3) **贪心优化保留基因集**：最大化"两基因都被留出"的实测组合数（= 0-seen 条数）
  4) 给出 留出比例 → (0-seen, 1-seen, 2-seen, 训练单基因, 训练组合) 的权衡曲线

用法: python3 -u analysis/split_audit.py
"""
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
DATASETS = {
    'norman2019': f'{DATA}/norman2019/norman2019_{{seed}}.h5ad',
    'dixitcombo': f'{DATA}/DixitCombo/dixit_combo_{{seed}}.h5ad',
}


def read_obs(path):
    import anndata
    ad = anndata.read_h5ad(path, backed='r')
    obs = ad.obs.copy()
    n_cells, n_genes = ad.shape
    ad.file.close()
    return obs, n_cells, n_genes


def parse_conditions(conds):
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


def greedy_holdout(genes, combos, n_holdout, trials=8, seed=0):
    """贪心选 n_holdout 个基因，最大化'两基因都在留出集内'的实测组合数。"""
    genes = list(genes)
    gidx = {g: i for i, g in enumerate(genes)}
    adj = {g: set() for g in genes}
    for _, (a, b) in combos:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    best = None
    for t in range(trials):
        rng = np.random.RandomState(seed + t)
        order = list(rng.permutation(genes))
        held, cnt = [], 0
        # 贪心：每次加入能使"新增完全位于留出集的组合"最多的基因
        cand = set(genes)
        while len(held) < n_holdout and cand:
            best_g, best_gain = None, -1
            hs = set(held)
            for g in cand:
                gain = sum(1 for nb in adj[g] if nb in hs)
                if gain > best_gain:
                    best_gain, best_g = gain, g
            held.append(best_g)
            cand.discard(best_g)
        held_set = set(held)
        cnt = sum(1 for _, (a, b) in combos if a in held_set and b in held_set)
        if best is None or cnt > best[1]:
            best = (set(held), cnt)
    return best


def main():
    out = {}
    for name, tmpl in DATASETS.items():
        seeds = [0, 1, 2] if name == 'norman2019' else [0]
        for seed in seeds:
            path = tmpl.format(seed=seed)
            if not os.path.exists(path):
                print(f'\n### {name} seed{seed}: 缺文件 {path}')
                continue
            obs, n_cells, n_genes = read_obs(path)
            conds = sorted(set(obs['condition'].astype(str)))
            singles, combos = parse_conditions(conds)
            genes = sorted({g for _, g in singles} | {g for _, c in combos for g in c})
            single_genes = sorted({g for _, g in singles})
            combo_only = sorted(set(genes) - set(single_genes))
            print(f'\n{"=" * 78}\n### {name} seed{seed}  ({n_cells} 细胞 × {n_genes} 基因)\n{"=" * 78}')
            print(f'  条件总数 {len(conds)}（含 ctrl）| 单基因条件 {len(singles)} | 双基因组合 {len(combos)}')
            print(f'  涉及基因 {len(genes)}（有单基因数据的 {len(single_genes)}）| 仅出现在组合里的 {len(combo_only)}')
            deg = Counter()
            for _, (a, b) in combos:
                deg[a] += 1
                deg[b] += 1
            print(f'  组合图: 边 {len(combos)}, 平均度 {2 * len(combos) / max(len(deg), 1):.2f}, '
                  f'最大度 {max(deg.values()) if deg else 0}')

            if 'split' in obs.columns:
                sp = obs['split'].astype(str).values
                cl = obs['condition'].astype(str).values
                tr = set(cl[sp == 'train'])
                te = set(cl[sp == 'test'])
                seen = {g for c in tr for g in c.split('+') if g != 'ctrl'}
                s0 = [cond for cond, (a, b) in combos
                      if cond in te and a not in seen and b not in seen]
                s1 = [cond for cond, (a, b) in combos
                      if cond in te and ((a in seen) != (b in seen))]
                s2 = [cond for cond, (a, b) in combos
                      if cond in te and a in seen and b in seen]
                uns = [cond for cond, g in singles if cond in te]
                print(f'  [现有 split] 训练条件 {len(tr)} | 测试: 0-seen {len(s0)}, 1-seen {len(s1)}, '
                      f'2-seen {len(s2)}, 未见单基因 {len(uns)}, 合计 {len(te)}')

            # ── 贪心留出曲线 ──
            print(f'  {"留出比例":>8} {"留出基因":>8} {"0-seen":>7} {"1-seen":>7} {"2-seen":>7} '
                  f'{"训练单基因":>10} {"训练组合":>8}')
            curve = []
            for frac in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                n_h = int(round(len(single_genes) * frac))
                held, n0 = greedy_holdout(single_genes, combos, n_h, seed=seed)
                seen = set(single_genes) - held
                s1 = sum(1 for _, (a, b) in combos
                         if (a in seen) != (b in seen))
                s2_all = sum(1 for _, (a, b) in combos if a in seen and b in seen)
                n_train_single = len(seen)
                # 与现有协议一致：2-seen 组合的 75% 进训练
                n_train_combo = int(round(s2_all * 0.75))
                s2 = s2_all - n_train_combo
                print(f'  {frac:>8.2f} {n_h:>8} {n0:>7} {s1:>7} {s2:>7} '
                      f'{n_train_single:>10} {n_train_combo:>8}')
                curve.append(dict(frac=frac, n_holdout=n_h, seen0=n0, seen1=s1, seen2=s2,
                                  train_single=n_train_single, train_combo=n_train_combo))
            out[f'{name}_seed{seed}'] = dict(
                n_conditions=len(conds), n_singles=len(singles), n_combos=len(combos),
                n_genes=len(genes), n_single_genes=len(single_genes), curve=curve)

    with open(os.path.join(ROOT, 'results', 'split_audit.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'\n结果写入 results/split_audit.json')


if __name__ == '__main__':
    main()

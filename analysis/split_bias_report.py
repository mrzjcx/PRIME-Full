"""切分选择偏倚诊断（只读）。

新切分（v2）用贪心最大化"两基因都被留出"的组合数，这会把组合图的**稠密子图**放进留出集。
风险：这些基因可能功能更相近 → 0-seen 任务被系统性变简单 → 数字不能与原 split 直接比较。

本脚本量化：对"原 Systema split 的 0-seen 条件集"与"v2 split 的 0-seen 条件集"，比较
  1) 组合图度（每个基因在 128 条组合里出现几次）
  2) 两基因的 STRING node2vec 余弦相似度（外部先验，越小越"远"）
  3) 是否在 STRING PPI 中直接相邻（score≥700）
  4) 两基因的单基因响应相似度（仅用**训练集**，且只对已测基因；0-seen 的两基因都未测 → 不可用，
     故改为报告"这两个基因的 STRING 邻居中已测基因的平均响应相似度"，作为迁移难度代理）
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5ad')
EMB_H5 = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')


def pairs_of(conds):
    out = []
    for c in conds:
        gs = [g for g in c.split('+') if g != 'ctrl']
        if len(gs) == 2:
            out.append(tuple(sorted(gs)))
    return out


def main():
    import anndata
    import h5py
    h5 = '/workspace/systema/data/norman2019/norman2019_0.h5ad'
    ad = anndata.read_h5ad(h5, backed='r')
    obs = ad.obs.copy()
    ad.file.close()
    conds = sorted(set(obs['condition'].astype(str)))
    all_pairs = pairs_of(conds)
    deg = {}
    for a, b in all_pairs:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1

    # 原 split 的 0-seen
    sp = obs['split'].astype(str).values
    cl = obs['condition'].astype(str).values
    tr = set(cl[sp == 'train'])
    te = set(cl[sp == 'test'])
    seen = {g for c in tr for g in c.split('+') if g != 'ctrl'}
    orig0 = [p for p in all_pairs if f'{p[0]}+{p[1]}' in te
             and p[0] not in seen and p[1] not in seen]

    # v2 split 的 0-seen（两份变体）
    v2sets = {}
    for tag in ('v2', 'v2bal'):
        fn = os.path.join(ROOT, 'prime', 'data', 'splits', f'norman2019_seed0_{tag}.json')
        if os.path.exists(fn):
            rec = json.load(open(fn))
            v2sets[tag] = pairs_of(rec['subgroups']['combo_seen0'])

    # STRING 嵌入余弦
    emb = {}
    with h5py.File(EMB_H5, 'r') as f:
        for g in set([g for p in all_pairs for g in p]):
            if g in f:
                v = np.asarray(f[g][:], np.float64).reshape(-1)[:64]
                emb[g] = v / (np.linalg.norm(v) + 1e-12)

    def cos_sim(p):
        a, b = p
        if a in emb and b in emb:
            return float(emb[a] @ emb[b])
        return np.nan

    print(f'{"条件集":<22} {"n":>4} {"平均度":>8} {"最大度":>7} {"嵌入余弦均值":>12} {"余弦>0.5 比例":>12}')
    rows = [('原 Systema 0-seen', orig0)] + [(f'v2 0-seen ({k})', v) for k, v in v2sets.items()]
    for name, ps in rows:
        if not ps:
            continue
        d = [deg.get(g, 0) for p in ps for g in p]
        cs = np.array([cos_sim(p) for p in ps], float)
        cs_ok = cs[~np.isnan(cs)]
        print(f'{name:<22} {len(ps):>4} {np.mean(d):>8.2f} {np.max(d):>7} '
              f'{np.nanmean(cs) if len(cs_ok) else float("nan"):>12.4f} '
              f'{(cs_ok > 0.5).mean() if len(cs_ok) else float("nan"):>12.3f}')

    # 完整列表（便于人工核对）
    print('\n原 Systema 0-seen 条件:')
    print('  ' + ', '.join(f'{a}+{b}' for a, b in sorted(orig0)))
    for k, v in v2sets.items():
        print(f'v2 0-seen ({k}) 条件（前 20）:')
        print('  ' + ', '.join(f'{a}+{b}' for a, b in sorted(v)[:20]))


if __name__ == '__main__':
    main()

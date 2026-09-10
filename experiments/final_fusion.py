"""最终融合: 三预测器加权 + 留一 seed 交叉验证选权重。

预测器:
  v26      — 检索(STRING+GO 邻居实测 Δ) + Ridge 回退(多描述符/去模板) + 交互项
  v23_ret  — 学习式检索（模型内注意力聚合响应库）
  prime_f_ens — 学习式嵌入模型（3×3 torch-seed 集成）

用法:
  python3 experiments/final_fusion.py                # 留一 seed 选择 + 全量融合
  python3 experiments/final_fusion.py --fixed 0.4 0.3 0.3
"""
import argparse, os, sys, itertools
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT)
from prime.data.dataset import PertDataset

DEFAULT_TAGS = ['v29', 'v23_ret', 'prime_f_ens']


DISPLAY = {'norman2019': 'Norman2019', 'reploglek562': 'ReplogleK562',
           'adamson2016': 'Adamson2016', 'dixitcombo': 'DixitCombo'}


def load(seed, tag, display='Norman2019'):
    p = pd.read_csv(os.path.join(RES, f'{display}_{seed}_{tag}_post-pred.csv'), index_col=0)
    g = pd.read_csv(os.path.join(RES, f'{display}_{seed}_{tag}_post-gt.csv'), index_col=0)
    return p, g


def score(pred, gt, ntr, pert, n_filter=None):
    """返回 (2-gene all, 0-seen) 的 corr_all_allpert"""
    out = {}
    idx_all = np.ones(len(ntr), bool) if n_filter is None else (ntr == n_filter)
    # 2-gene = n_train >= 0 且条件含 '+'（1-gene 为 'X+ctrl'）—— 由调用方过滤
    cs = []
    for i in np.where(idx_all)[0]:
        a, b = pred[i] - pert, gt[i] - pert
        cs.append(pearsonr(a, b)[0] if np.std(a) > 1e-9 and np.std(b) > 1e-9 else 0.0)
    return float(np.mean(cs)) if cs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--tags', nargs='+', default=DEFAULT_TAGS)
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--out-tag', default='v28')
    ap.add_argument('--fixed', nargs=3, type=float, default=None)
    ap.add_argument('--step', type=float, default=0.1)
    args = ap.parse_args()

    # 数据与参考量
    display = DISPLAY.get(args.dataset, 'Norman2019')
    h5 = {'norman2019': '/workspace/systema/data/norman2019/norman2019_0.h5ad',
          'reploglek562': '/workspace/systema/data/replogle_k562/reploglek562_0.h5ad',
          'adamson2016': '/workspace/systema/data/adamson2016/adamson2016_0.h5ad'}[args.dataset]
    ds = PertDataset(h5, seed=0, device='cpu')
    pert = ds.pert_centroid('train')
    is_two = lambda c: '+' in c and 'ctrl' not in c

    tags = args.tags
    data = {}
    for seed in args.seeds:
        try:
            first, g = load(seed, tags[0], display)
            others = {t: load(seed, t, display)[0] for t in tags[1:]}
        except FileNotFoundError as e:
            print(f'seed{seed}: 缺文件 {e.filename}, 跳过'); continue
        cols = [c for c in first.columns if c != 'n_train']
        conds = list(first.index)
        two_mask = np.array([is_two(c) for c in conds])
        ntr = first['n_train'].values
        P = {tags[0]: first[cols].values}
        P.update({t: others[t][cols].values for t in tags[1:]})
        data[seed] = dict(cols=cols, conds=conds, two=two_mask, ntr=ntr,
                          gt=g[cols].values, P=P)

    def eval_weights(w, seeds):
        r_all, r_0 = [], []
        for s in seeds:
            d = data[s]
            pred = sum(wi * d['P'][t] for wi, t in zip(w, tags))
            m = d['two']
            # 2-gene all = n_train 0/1/2（two-mask 已排除 1-gene）
            r_all.append(score(pred, d['gt'], d['ntr'], pert, None) if m.all() else
                         float(np.mean([score(pred[[i]], d['gt'][[i]], d['ntr'][[i]], pert) for i in np.where(m)[0]])))
            r_0.append(float(np.mean([score(pred[[i]], d['gt'][[i]], d['ntr'][[i]], pert)
                                      for i in np.where(m & (d['ntr'] == 0))[0]])) if (m & (d['ntr']==0)).any() else 0.0)
        return float(np.mean(r_all)), float(np.mean(r_0))

    if args.fixed:
        w = tuple(args.fixed)
        assert len(w) == len(tags), '固定权重个数需与 --tags 一致'
        a, z = eval_weights(w, list(data.keys()))
        print(f'固定权重 {w}: 2-gene all={a:.4f}  0-seen={z:.4f}')
    else:
        steps = np.arange(0, 1 + 1e-9, args.step)
        grid = []
        n = len(tags)

        def rec(prefix, remaining):
            if len(prefix) == n - 1:
                last = round(1 - sum(prefix), 3)
                if last >= -1e-9:
                    grid.append(tuple(prefix) + (max(last, 0.0),))
                return
            for v in steps:
                if sum(prefix) + v <= 1 + 1e-9:
                    rec(prefix + [round(v, 3)], remaining - 1)

        if n > 4:
            raise SystemExit('网格搜索最多支持 4 个预测器, 请用 --fixed')
        rec([], n)
        print(f'权重网格: {len(grid)} 组, 留一 seed 交叉验证（目标 = 0.5·2gene + 0.5·0-seen）')
        best_w, best_s = None, -9
        for w in grid:
            scores = []
            for held in data:
                tr = [s for s in data if s != held]
                if not tr:
                    continue
                a, z = eval_weights(w, tr)
                scores.append(0.5 * a + 0.5 * z)
            s = float(np.mean(scores))
            if s > best_s:
                best_s, best_w = s, w
        print(f'留一选择的最优权重: {best_w} (LOO 目标 {best_s:.4f})')
        w = best_w
        a, z = eval_weights(w, list(data.keys()))
        print(f'全 seed 评估: 2-gene all={a:.4f}  0-seen={z:.4f}')
    print('\n最终权重: ' + ', '.join(f'{t}={wi}' for t, wi in zip(tags, w)))

    for s in data:
        d = data[s]
        pred = sum(wi * d['P'][t] for wi, t in zip(w, tags))
        out = pd.DataFrame(pred, columns=d['cols'])
        out.insert(0, 'n_train', d['ntr']); out.insert(0, 'condition', d['conds'])
        out.to_csv(os.path.join(RES, f'{display}_{s}_{args.out_tag}_post-pred.csv'), index=False)
        gt = pd.DataFrame(d['gt'], columns=d['cols'])
        gt.insert(0, 'n_train', d['ntr']); gt.insert(0, 'condition', d['conds'])
        gt.to_csv(os.path.join(RES, f'{display}_{s}_{args.out_tag}_post-gt.csv'), index=False)
    print(f'融合预测已写出: {args.out_tag} ({len(data)} seeds)')


if __name__ == '__main__':
    main()

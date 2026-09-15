"""PRIME-F1 Step 0：模块级判决性测量（只读，全部 train-only）。

目的：在写任何模型代码之前，先回答四个"要不要建这个模块"的问题。
     每个测量都带预设判据；判据在看结果之前写死，避免事后解释。

  M1 分数构成表    —— 零参数天花板：CRP（共享响应程序）/ additive / retrieval(CARE)
  M2 响应低秩性    —— 训练集效应矩阵 SVD + 置换 null 定 r + 测试集低秩投影上限
  M3 知识核可学习性 —— 留一已测基因交叉验证（**0-seen 风险闸门**）
  M4 交互项可预测性 —— 训练集内部交叉验证

判据（预先写死）：
  M3-GATE: 若「学习式映射(ridge)」在留一已测基因上的 corr/R² 不能显著超过
           「固定 cos³ 核」，则判定"知识→响应"不可学 → 0-seen 不作为主攻方向。
  M4-GATE: 若交互项 I 在训练集内部交叉验证的 R² <= 0，则不建交互头，如实报告边界。

用法：
  python3 -u analysis/step0_module_tests.py --seeds 0 1 2 --out results/step0
"""
import argparse
import gc
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy.stats import pearsonr, wilcoxon  # noqa: E402

from prime.config import DATA_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402
from experiments.pruned_model import PrunedRetrievalModel  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')


# ─────────────────────────── 工具 ───────────────────────────
def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def r2(a_true, a_pred):
    """向量 R²（均匀权重；= Mejia R²_w 在均匀权重下的形式）"""
    a_true, a_pred = np.asarray(a_true, float), np.asarray(a_pred, float)
    ss_tot = float(((a_true - a_true.mean()) ** 2).sum())
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ((a_true - a_pred) ** 2).sum() / ss_tot)


def load_seed(seed):
    ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
    ctrl = ds.ctrl_mean('train')
    pert = ds.pert_centroid('train')
    _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
    bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
    te = ds.split_mask('test')
    tr = ds.split_mask('train')
    return ds, ctrl, pert, valid, bank, te, tr


def cond_centroids(ds, mask):
    """{condition: (centroid, n_cells)}，只含非 ctrl 条件"""
    out = {}
    for c in np.unique(ds.conditions[mask]):
        if c == 'ctrl':
            continue
        cm = mask & (ds.conditions == c)
        n = int(cm.sum())
        if n == 0:
            continue
        out[c] = (ds.adata.X[cm].mean(axis=0), n)
    return out


def shared_program(ds, tr):
    """Δ̄_shared：训练集全部扰动条件（ctrl 参考）的平均响应，零参数。"""
    trc = cond_centroids(ds, tr)
    ctrl = ds.ctrl_mean('train')
    d = np.stack([v[0] - ctrl for v in trc.values()])
    return d.mean(0).astype(np.float32), len(trc)


def strata(cond, valid, ds):
    gs = [g for g in cond.split('+') if g != 'ctrl']
    n_seen = sum(1 for g in gs if valid[ds.gene2idx[g]])
    if len(gs) == 1:
        return '1-gene', n_seen
    return '2-gene', n_seen


# ─────────────────────────── M1 ───────────────────────────
def m1_score_decomposition(ds, ctrl, pert, valid, bank, tr, te):
    """零参数天花板：CRP / additive / retrieval 在同一批测试条件上的指标。"""
    shared, n_train_cond = shared_program(ds, tr)
    retrieval = PrunedRetrievalModel(ds, EMB, k=15, calib=True)

    gt = cond_centroids(ds, te)
    rows = []
    for c, (g_c, n_cells) in gt.items():
        kind, n_seen = strata(c, valid, ds)
        gids = ds._parse(c)
        d_true_c = g_c - ctrl
        d_true_p = g_c - pert

        d_shared = shared.copy()
        d_add = np.zeros_like(d_shared)
        for g in gids:
            d_add = d_add + (bank[g] if valid[g] else shared)
        d_ret = retrieval.predict_condition(gids) - ctrl

        de20 = np.argsort(np.abs(d_true_c))[-20:]
        for name, dh in (('CRP', d_shared), ('additive', d_add), ('retrieval', d_ret)):
            # 预测的完整表达 = ctrl + dh；O_pert 参考下 p - O_pert = dh + (ctrl - O_pert)
            rows.append(dict(
                seed=ds.seed, condition=c, kind=kind, n_seen=n_seen, method=name,
                corr_all=pc(dh, d_true_c),
                corr_all_allpert=pc(dh + (ctrl - pert), d_true_p),
                mse_20de=float(np.mean((dh[de20] - d_true_c[de20]) ** 2)),
                # 该条件中"非 CRP"能量的占比（CRP 解释不了的份额）
                resid_energy_frac=float(((d_true_c - d_shared) ** 2).sum() /
                                        max((d_true_c ** 2).sum(), 1e-12)),
            ))
    df = pd.DataFrame(rows)
    scen = [('2-gene all', (df.kind == '2-gene')),
            ('0-seen', (df.kind == '2-gene') & (df.n_seen == 0)),
            ('1-seen', (df.kind == '2-gene') & (df.n_seen == 1)),
            ('2-seen', (df.kind == '2-gene') & (df.n_seen == 2)),
            ('1-gene', (df.kind == '1-gene'))]
    print(f'\n===== M1 分数构成表（seed{ds.seed}，训练扰动条件 {n_train_cond} 个）=====')
    print(f'{"场景":<10} {"方法":<10} {"n":>4} {"corr_all":>9} {"corr_all_allpert":>17} {"mse_20de":>9} {"残差能量占比":>12}')
    for label, mask in scen:
        sub = df[mask]
        if not len(sub):
            continue
        for name in ('CRP', 'additive', 'retrieval'):
            s = sub[sub.method == name]
            print(f'{label:<10} {name:<10} {len(s):>4} {s.corr_all.mean():>9.4f} '
                  f'{s.corr_all_allpert.mean():>17.4f} {s.mse_20de.mean():>9.4f} '
                  f'{s.resid_energy_frac.mean():>12.4f}')
        print('-' * 78)
    return df


# ─────────────────────────── M2 ───────────────────────────
def m2_low_rank(ds, ctrl, tr, te, n_perm=20, rng_seed=0):
    """训练集效应矩阵的 SVD + 置换 null 定 r + 测试集低秩投影上限。"""
    trc = cond_centroids(ds, tr)
    A = np.stack([v[0] - ctrl for v in trc.values()]).astype(np.float64)
    A = A - A.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)

    rng = np.random.RandomState(rng_seed)
    null_top = []
    for _ in range(n_perm):
        Ap = np.stack([rng.permutation(A[:, j]) for j in range(A.shape[1])], axis=1)
        Ap = Ap - Ap.mean(0, keepdims=True)
        null_top.append(np.linalg.svd(Ap, compute_uv=False))
    null_top = np.stack(null_top)                      # [n_perm, min(n,p)]
    thr = np.percentile(null_top, 95, axis=0)
    r_sig = int((S > thr[:len(S)]).sum())

    # 测试集：低秩投影能解释多少真值能量 / 相关性
    gtc = cond_centroids(ds, te)
    expl, corrs = [], []
    for c, (g_c, _) in gtc.items():
        d = (g_c - ctrl) - A.mean(0)                   # 中心化到与 A 相同参照
        for r in sorted({1, 5, 10, 20, r_sig}):
            if r <= 0 or r > Vt.shape[0]:
                continue
            proj = (d @ Vt[:r].T) @ Vt[:r]
            expl.append(dict(condition=c, r=r,
                             energy=float((proj ** 2).sum() / max((d ** 2).sum(), 1e-12)),
                             corr=pc(proj, d)))
    edf = pd.DataFrame(expl).rename(columns={'corr': 'corr_recon'})   # 'corr' 与 DataFrame.corr 方法同名，改掉
    print(f'\n===== M2 响应低秩性（seed{ds.seed}，训练条件 {A.shape[0]} × 基因 {A.shape[1]}）=====')
    print(f'  置换 null(95%) 显著方向数 r = {r_sig}')
    print('  前 12 个奇异值: ' + ', '.join(f'{s:.1f}' for s in S[:12]))
    print(f'  {"r":>4} {"测试集能量解释率":>14} {"测试集重构 corr":>16}')
    for r in sorted(edf.r.unique()):
        s = edf[edf.r == r]
        print(f'  {r:>4} {s["energy"].mean():>14.4f} {s["corr_recon"].mean():>16.4f}')
    return dict(r_sig=r_sig, S=S.tolist()[:30], expl=edf)


# ─────────────────────────── M3 ───────────────────────────
def m3_kernel_cv(ds, valid, bank, emb_path=EMB, k=15, power=3.0):
    """留一已测基因：固定 cos³ 核 vs 全局均值 vs 学习式 ridge 映射。"""
    import h5py
    N, No = ds.n_genes, ds.n_hvg
    X = np.zeros((N, 64), np.float32)
    hit = 0
    with h5py.File(emb_path, 'r') as f:
        for i, g in enumerate(ds.ext_gene_names):
            if g in f:
                X[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
                hit += 1
    no_emb = np.linalg.norm(X, axis=1) < 1e-9
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    Xs[no_emb] = 0.0
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)

    meas = np.where(valid)[0]
    meas = meas[~no_emb[meas]]
    rows = []
    for gi, g in enumerate(meas):
        others = np.array([h for h in meas if h != g])
        B = bank[others]                                # [m, No]
        gmean = B.mean(0)
        # (a) 固定 cos³ 核（= CARE 的检索规则）
        sim = Xn[others] @ Xn[g]
        top = np.argsort(-sim)[:k]
        w = np.clip(sim[top], 0, None) ** power
        d_cos = (B[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
        # (b) 全局均值
        d_gm = gmean
        # (c) 学习式映射：ridge(嵌入 → 响应)，用其余已测基因拟合
        F = np.hstack([Xs[others], np.ones((len(others), 1), np.float32)])
        lam = 1.0
        W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ B)   # [d+1, No]
        d_ridge = np.hstack([Xs[g], [1.0]]) @ W
        # (d) oracle 天花板：与真值最相关的单个已测基因
        tru = bank[g]
        cors = np.array([pc(B[j], tru) for j in range(len(others))])
        d_oracle = B[int(np.argmax(cors))]
        rows.append(dict(gene=ds.ext_gene_names[g],
                         corr_cos=pc(d_cos, tru), r2_cos=r2(tru, d_cos),
                         corr_gm=pc(d_gm, tru), r2_gm=r2(tru, d_gm),
                         corr_ridge=pc(d_ridge, tru), r2_ridge=r2(tru, d_ridge),
                         corr_oracle=pc(d_oracle, tru), r2_oracle=r2(tru, d_oracle)))
    df = pd.DataFrame(rows)
    print(f'\n===== M3 知识核可学习性（seed{ds.seed}，留一已测基因 n={len(df)}，嵌入命中 {hit}/{N}）=====')
    print(f'  {"方法":<16} {"mean corr":>10} {"median corr":>12} {"mean R²":>9}')
    for name, tag in (('cos³ 核(CARE)', 'cos'), ('全局均值', 'gm'),
                      ('学习式 ridge', 'ridge'), ('oracle 单邻居', 'oracle')):
        print(f'  {name:<16} {df["corr_" + tag].mean():>10.4f} '
              f'{df["corr_" + tag].median():>12.4f} {df["r2_" + tag].mean():>9.4f}')
    for a, b in (('ridge', 'cos'), ('ridge', 'gm'), ('cos', 'gm')):
        d = df[f'corr_{a}'] - df[f'corr_{b}']
        try:
            p = wilcoxon(d).pvalue
        except Exception:
            p = np.nan
        print(f'  配对 Wilcoxon {a} vs {b}: Δcorr={d.mean():+.4f}  p={p:.4g}')
    return df


# ─────────────────────────── M4 ───────────────────────────
def m4_interaction(ds, ctrl, valid, bank, tr, te):
    """交互项 I = Δ12 − Δ1 − Δ2 的幅度与可预测性（训练集内部留一 CV）。"""
    def collect(mask):
        out = []
        for c in np.unique(ds.conditions[mask]):
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) != 2:
                continue
            gi = [ds.gene2idx[g] for g in gs]
            if not all(valid[x] for x in gi):
                continue
            cm = mask & (ds.conditions == c)
            if int(cm.sum()) < 5:
                continue
            d12 = ds.adata.X[cm].mean(axis=0) - ctrl
            add = bank[gi[0]] + bank[gi[1]]
            out.append(dict(cond=c, i=gi[0], j=gi[1], d12=d12, d1=bank[gi[0]],
                            d2=bank[gi[1]], add=add, I=d12 - add))
        return out
    trs, tes = collect(tr), collect(te)
    print(f'\n===== M4 交互项（seed{ds.seed}）=====')
    allc = trs + tes
    if not allc:
        print('  无"两单基因均已测"的组合条件，跳过')
        return None
    for tag, lst in (('train', trs), ('test', tes)):
        if not lst:
            continue
        rat = np.array([np.linalg.norm(x['I']) / max(np.linalg.norm(x['add']), 1e-12) for x in lst])
        cos = np.array([np.dot(x['I'], x['add']) /
                        max(np.linalg.norm(x['I']) * np.linalg.norm(x['add']), 1e-12) for x in lst])
        efrac = np.array([(x['I'] ** 2).sum() / max((x['d12'] ** 2).sum(), 1e-12) for x in lst])
        print(f'  [{tag}] n={len(lst)}  ‖I‖/‖add‖={rat.mean():.4f}  cos(I,add)={cos.mean():+.4f}  '
              f'I 能量占 Δ12 比例={efrac.mean():.4f}')

    # 可预测性：留一组合 CV，标量特征 → I 在 top-r 子空间上的投影
    if len(trs) >= 12:
        A = np.stack([x['d12'] for x in trs])
        A = A - A.mean(0, keepdims=True)
        Vt = np.linalg.svd(A, full_matrices=False)[2][:10]
        Y = np.stack([x['I'] @ Vt.T for x in trs])          # [n, 10]
        Feat = np.stack([[np.dot(x['d1'], x['d2']) /
                          max(np.linalg.norm(x['d1']) * np.linalg.norm(x['d2']), 1e-12),
                          np.linalg.norm(x['add']), np.linalg.norm(x['d1']),
                          np.linalg.norm(x['d2']),
                          np.dot(x['add'], x['I']) /
                          max(np.linalg.norm(x['add']) * np.linalg.norm(x['I']), 1e-12)]
                         for x in trs])
        F = np.hstack([Feat[:, :4], np.ones((len(trs), 1))])   # 只用不依赖 I 的 4 个特征
        preds = np.zeros_like(Y)
        for i in range(len(trs)):
            m = np.arange(len(trs)) != i
            lam = 1.0
            W = np.linalg.solve(F[m].T @ F[m] + lam * np.eye(F.shape[1]), F[m].T @ Y[m])
            preds[i] = F[i] @ W
        r2_clean = r2(Y.ravel(), preds.ravel())
        corr_clean = pc(Y.ravel(), preds.ravel())
        # 参照：I ≡ 0
        r2_zero = r2(Y.ravel(), np.zeros_like(Y).ravel())
        print(f'  [CV] 标量特征→交互谱系数: R²={r2_clean:+.4f}  corr={corr_clean:+.4f}  '
              f'R²(I≡0)={r2_zero:+.4f}')
    return dict(n_train=len(trs), n_test=len(tes))


# ─────────────────────────── main ───────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = {}
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}\n{"=" * 78}', flush=True)
        ds, ctrl, pert, valid, bank, te, tr = load_seed(seed)
        d1 = m1_score_decomposition(ds, ctrl, pert, valid, bank, tr, te)
        d1.to_csv(os.path.join(args.out, f'm1_score_decomposition_seed{seed}.csv'), index=False)
        d2 = m2_low_rank(ds, ctrl, tr, te)
        d3 = m3_kernel_cv(ds, valid, bank)
        d3.to_csv(os.path.join(args.out, f'm3_kernel_cv_seed{seed}.csv'), index=False)
        d4 = m4_interaction(ds, ctrl, valid, bank, tr, te)
        summary[f'seed{seed}'] = dict(m1_n=int(len(d1)), m2_r_sig=d2['r_sig'], m3_n=len(d3), m4=d4)
        del ds, d1
        gc.collect()

    with open(os.path.join(args.out, 'step0_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n完成，结果写入 {args.out}/')


if __name__ == '__main__':
    main()

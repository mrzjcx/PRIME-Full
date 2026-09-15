"""PRIME-F1 v0 训练：两个模块各训各的任务（避免"用先验覆盖训练目标"）。

任务分解（与 Step 0 的证据一一对应）:
  T1 知识→响应（M1+M2+M3+M4）: 已测基因 g 的特征 → 实测单基因响应 bank[g]
      评估 = K 折交叉验证（留出基因），对标固定 cos³ 核与全局均值（step0e 协议）
  T2 交互（M5）: 训练集组合 (i,j) → 实测交互 I = Δ12 − Δi − Δj（编码器冻结）

推理（嵌套，保证"增益=学习"可识别）:
  Δ̂(P) = Σ_{g∈P} [ bank[g]（已测） | δ̂_g（未测，T1 输出） ] + Î(g1,g2)（T2 输出）

用法:
  python3 -u -m prime.train_f1 --dataset norman2019 --seed 0 --device cuda:0 \
      --split-json prime/data/splits/norman2019_seed0_v2.json --out-tag pf1v0_v2
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from prime.config import DATA_DIR, OUT_DIR  # noqa: E402
from prime.data.dataset import PertDataset  # noqa: E402
from prime.data.features import build_features, pair_scalars  # noqa: E402
from experiments.pruned_model import PrunedRetrievalModel  # noqa: E402
from prime.model.prime_f1 import PRIME_F1  # noqa: E402

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
DISPLAY = {'norman2019': ('norman2019', 'Norman2019'),
           'dixitcombo': ('DixitCombo', 'DixitCombo')}
H5 = {'norman2019': os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad'),
      'dixitcombo': '/workspace/systema/data/DixitCombo/dixit_combo_{seed}.h5ad'}


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build_mask_matrix_graph(graphs, n_genes, k=500):
    """候选响应基因掩码：PPI + GO 邻居按权重取 top-K（每基因一行）。"""
    score = np.zeros((n_genes, n_genes), np.float32)
    for rel in ('ppi', 'go_similar'):
        ei, ew = graphs[rel]
        ei, ew = ei.numpy(), ew.numpy()
        np.add.at(score, (ei[0], ei[1]), ew)
    return _topk_mask(score, k)


def build_mask_matrix_corr(ds, k=500, n_cells=3000):
    """候选响应基因掩码：ctrl 细胞内与靶基因 |相关| top-K（PRIME-next 的 α 掩码口径）。"""
    idx = np.where(ds.control)[0]
    if len(idx) > n_cells:
        idx = idx[np.random.RandomState(0).choice(len(idx), n_cells, replace=False)]
    Z = ds.adata.X[idx]
    Z = (Z - Z.mean(0, keepdims=True)) / (Z.std(0) + 1e-8)
    C = (Z.T @ Z) / Z.shape[0]
    np.fill_diagonal(C, 0.0)
    score = np.zeros((ds.n_genes, ds.n_genes), np.float32)
    score[:ds.n_hvg, :ds.n_hvg] = np.abs(C).astype(np.float32)
    return _topk_mask(score, k)


def _topk_mask(score, k):
    n = score.shape[0]
    k = min(k, n - 1)
    idx = np.argpartition(-score, k, axis=1)[:, :k]
    M = np.zeros((n, n), bool)
    M[np.repeat(np.arange(n), k), idx.ravel()] = True
    M[np.arange(n), np.arange(n)] = True
    return M


def wmse(pred, y, w):
    return (((pred - y) ** 2) * w[None, :]).sum(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', default='pf1v0')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--epochs-int', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--mask-k', type=int, default=500)
    ap.add_argument('--mask-source', default='corr', choices=['corr', 'graph'],
                    help='α 掩码来源：corr=ctrl 共表达相关 top-K（默认）；graph=PPI/GO 邻域 top-K')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--n-ens', type=int, default=5, help='每次拟合的集成成员数（不同初始化）')
    ap.add_argument('--no-mask', action='store_true')
    ap.add_argument('--calib', type=int, default=1, help='1=对未见基因预测做幅度校准（与 CARE 同口径）')
    ap.add_argument('--blend-w', type=float, default=0.5,
                    help='未见基因预测 = w·模型 + (1−w)·CARE检索；w=1 即纯模型')
    ap.add_argument('--no-alpha', action='store_true')
    ap.add_argument('--no-inter', action='store_true')
    ap.add_argument('--no-graph', action='store_true')
    ap.add_argument('--linear-enc', action='store_true')
    ap.add_argument('--alpha-mode', default='exp_mask', choices=['exp_mask', 'sigmoid'])
    ap.add_argument('--augment-feats', action='store_true',
                    help='特征追加 PPI/GO 一阶平滑（A·F）与度数')
    ap.add_argument('--coef-src', default='both', choices=['f', 'h', 'both'],
                    help="f=线性头直接吃原始特征（嵌套 ridge，默认）；h=吃图平滑后的表示")
    ap.add_argument('--split-json', default=None)
    ap.add_argument('--out-tag', default=None)
    args = ap.parse_args()

    subdir, display = DISPLAY[args.dataset]
    tag = args.out_tag or args.method
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'=== PRIME-F1 v0 | {display} seed{args.seed} | {tag} | {dev} ===', flush=True)
    t0 = time.time()
    ds = PertDataset(H5[args.dataset].format(seed=args.seed), seed=args.seed,
                     device='cpu', split_json=args.split_json)
    ctrl = ds.ctrl_mean('train')
    pert = ds.pert_centroid('train')
    _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
    bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
    meas = np.where(valid)[0]

    F, graphs = build_features(ds, cache_dir=os.path.join(ROOT, 'graphs'),
                               augment=args.augment_feats)
    M = (build_mask_matrix_corr(ds, k=args.mask_k) if args.mask_source == 'corr'
         else build_mask_matrix_graph(graphs, ds.n_genes, k=args.mask_k))
    Mg = build_mask_matrix_graph(graphs, ds.n_genes, k=args.mask_k)   # 诊断用（需在搬到 GPU 前算）
    F_t = torch.as_tensor(F, device=dev)
    graphs = {k: (v[0].to(dev), v[1].to(dev)) for k, v in graphs.items()
              if k in ('ppi', 'go_similar')}
    bank_t = torch.as_tensor(bank, device=dev)

    Bm = bank[meas]
    Vt = np.linalg.svd(Bm - Bm.mean(0, keepdims=True), full_matrices=False)[2]
    r = min(args.rank, Vt.shape[0])
    B = np.ascontiguousarray(Vt[:r])

    cov20 = [float(M[g][np.argsort(np.abs(bank[g]))[-20:]].mean()) for g in meas]
    print(f'  特征 {F.shape} | PPI {graphs["ppi"][0].shape[1]} 边 | '
          f'GO {graphs["go_similar"][0].shape[1]} 边 | 响应库 {len(meas)} 基因', flush=True)
    cov20_g = [float(Mg[g][np.argsort(np.abs(bank[g]))[-20:]].mean()) for g in meas]
    print(f'  低秩基 r={r} | 掩码来源={args.mask_source} top-{args.mask_k}', flush=True)
    print(f'    对真值 top-20 DE 覆盖率: 当前掩码 {np.mean(cov20):.3f} | '
          f'PPI/GO 邻域掩码 {np.mean(cov20_g):.3f}', flush=True)

    logdeg = np.zeros((ds.n_genes, 2), np.float32)
    for ri, rel in enumerate(('ppi', 'go_similar')):
        ei, ew = graphs[rel]
        d = torch.zeros(ds.n_genes, device=dev).index_add_(0, ei[1], ew).cpu().numpy()
        logdeg[:, ri] = np.log1p(d)
    logdeg_t = torch.as_tensor(logdeg, device=dev)

    w = np.abs(Bm).mean(0)
    w = w / (w.sum() + 1e-12)
    w_t = torch.as_tensor(w, device=dev).float()

    def new_model():
        m = PRIME_F1(ds.n_genes, ds.n_hvg, F.shape[1], rank=r, hidden=args.hidden,
                     dropout=args.dropout, use_graph=not args.no_graph,
                     use_alpha=not args.no_alpha, use_inter=not args.no_inter,
                     use_mask=not args.no_mask, linear_enc=args.linear_enc,
                     coef_src=args.coef_src, alpha_mode=args.alpha_mode).to(dev)
        m.B.copy_(torch.as_tensor(B, device=dev))
        m.resp_mean.copy_(torch.as_tensor(Bm.mean(0), device=dev))
        m.logdeg.copy_(logdeg_t)
        return m

    def fit_ensemble(train_idx, epochs, n_ens):
        """训练 n_ens 个不同初始化的成员，返回 (模型列表)。"""
        return [fit_gene_head(train_idx, epochs) for _ in range(max(1, n_ens))]

    def eval_ensemble(models, test_idx):
        preds = [eval_gene_head(m, test_idx) for m in models]
        return np.mean(preds, 0)

    def fit_gene_head(train_idx, epochs, model=None):
        m = model or new_model()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                lr=args.lr, weight_decay=args.wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        gidx = torch.as_tensor(train_idx, device=dev)
        y = bank_t[gidx]
        masks = torch.as_tensor(M[train_idx], device=dev).float() if not args.no_mask else None
        m.train()
        for ep in range(epochs):
            m.clear_cache()
            h = m.encode(F_t, graphs)
            loss = wmse(m.gene_response(h, gidx, masks, F=F_t), y, w_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step()
            sch.step()
        return m

    def eval_gene_head(m, test_idx):
        m.eval()
        with torch.no_grad():
            m.clear_cache()
            h = m.encode(F_t, graphs)
            gidx = torch.as_tensor(test_idx, device=dev)
            masks = torch.as_tensor(M[test_idx], device=dev).float() if not args.no_mask else None
            return m.gene_response(h, gidx, masks, F=F_t).cpu().numpy()

    # ── T1：知识→响应 K 折交叉验证（主证据）──
    rng = np.random.RandomState(args.seed)
    folds = np.array_split(rng.permutation(len(meas)), args.folds)
    cv_corr, cv_gm, cv_cos, cv_ridge = [], [], [], []
    Xn = F[:, :64] / (np.linalg.norm(F[:, :64], axis=1, keepdims=True) + 1e-9)
    for k in range(args.folds):
        te_i = meas[folds[k]]
        tr_i = meas[np.concatenate([folds[j] for j in range(args.folds) if j != k])]
        ms = fit_ensemble(tr_i, args.epochs, args.n_ens)
        pred = eval_ensemble(ms, te_i)
        for a, g in enumerate(te_i):
            cv_corr.append(pc(pred[a], bank[g]))
            cv_gm.append(pc(bank[tr_i].mean(0), bank[g]))
            sim = Xn[tr_i] @ Xn[g]
            top = np.argsort(-sim)[:15]
            ww = np.clip(sim[top], 0, None) ** 3
            dcos = (bank[tr_i][top] * ww[:, None]).sum(0) / max(ww.sum(), 1e-9)
            cv_cos.append(pc(dcos, bank[g]))
        # 闭式 ridge 参考（step0e 口径：折内基 + 折内中心 + 折内回归器）
        Btr = bank[tr_i]
        mu = Btr.mean(0)
        Vr = np.linalg.svd(Btr - mu, full_matrices=False)[2][:r]
        Y = (Btr - mu) @ Vr.T
        Fr = np.hstack([F[tr_i], np.ones((len(tr_i), 1), np.float32)])
        W = np.linalg.solve(Fr.T @ Fr + 10.0 * np.eye(Fr.shape[1]), Fr.T @ Y)
        d_rg = (np.hstack([F[te_i], np.ones((len(te_i), 1), np.float32)]) @ W) @ Vr + mu
        for a, g in enumerate(te_i):
            cv_ridge.append(pc(d_rg[a], bank[g]))
        print(f'  [CV fold{k}] 留出 {len(te_i)} 基因 | corr={np.mean(cv_corr[-len(te_i):]):.4f}', flush=True)
    cv_corr, cv_gm, cv_cos, cv_ridge = map(np.array, (cv_corr, cv_gm, cv_cos, cv_ridge))
    print(f'\n  === T1 知识→响应 {args.folds} 折 CV（n={len(cv_corr)} 基因）===')
    print(f'    PRIME-F1  : corr={cv_corr.mean():.4f}')
    print(f'    cos³ 核   : corr={cv_cos.mean():.4f}')
    print(f'    全局均值  : corr={cv_gm.mean():.4f}')
    print(f'    ridge 参考: corr={cv_ridge.mean():.4f}   ← step0e 的闭式学习基线（必须超过它）')
    from scipy.stats import wilcoxon
    for name, arr in (('cos³ 核', cv_cos), ('全局均值', cv_gm), ('ridge 参考', cv_ridge)):
        d = cv_corr - arr
        try:
            pv = wilcoxon(d).pvalue
        except Exception:
            pv = float('nan')
        print(f'    vs {name}: Δ={d.mean():+.4f} p={pv:.4g}')

    models = fit_ensemble(meas, args.epochs, args.n_ens)
    model = models[0]        # 交互头用第 0 个成员的编码器（其余成员供基因级集成）

    # ── T2：交互头（编码器冻结）──
    tr = ds.split_mask('train')

    def collect_combos(mask):
        out = []
        for c in np.unique(ds.conditions[mask]):
            gs = [g for g in c.split('+') if g != 'ctrl']
            if len(gs) != 2:
                continue
            gi = [ds.gene2idx[g] for g in gs]
            if not all(valid[x] for x in gi):
                continue
            mm = mask & (ds.conditions == c)
            if int(mm.sum()) < 5:
                continue
            d12 = ds.adata.X[mm].mean(0) - ctrl
            out.append((gi[0], gi[1], (d12 - bank[gi[0]] - bank[gi[1]]).astype(np.float32)))
        return out

    trc = collect_combos(tr)
    int_cv = []
    int_trained = False
    if len(trc) >= 10 and not args.no_inter:
        model.eval()
        model.clear_cache()
        with torch.no_grad():
            h = model.encode(F_t, graphs)

        def run_int(examples, epochs, train=True):
            i_idx = torch.as_tensor([e[0] for e in examples], device=dev)
            j_idx = torch.as_tensor([e[1] for e in examples], device=dev)
            scal = torch.as_tensor(np.stack([pair_scalars(bank[e[0]], bank[e[1]])
                                             for e in examples]), device=dev)
            y = torch.as_tensor(np.stack([e[2] for e in examples]), device=dev)
            if train:
                opt = torch.optim.AdamW(model.int_mlp.parameters(), lr=args.lr,
                                        weight_decay=args.wd)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                for ep in range(epochs):
                    loss = wmse(model.interaction_batch(h, i_idx, j_idx, scal), y, w_t)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
            with torch.no_grad():
                return model.interaction_batch(h, i_idx, j_idx, scal).cpu().numpy()

        print(f'\n  T2 交互头：训练组合 {len(trc)} 条（两单基因均已测）', flush=True)
        nf = min(args.folds, max(2, len(trc) // 6))
        for hold in np.array_split(rng.permutation(len(trc)), nf):
            hold_set = set(hold.tolist())
            trs = [trc[t] for t in range(len(trc)) if t not in hold_set]
            saved = {kk: v.clone() for kk, v in model.int_mlp.state_dict().items()}
            run_int(trs, args.epochs_int, train=True)
            pr = run_int([trc[t] for t in hold], 0, train=False)
            for a, t in enumerate(hold):
                int_cv.append(pc(pr[a], trc[t][2]))
            model.int_mlp.load_state_dict(saved)
        print(f'  T2 交互头 CV: corr={np.mean(int_cv):+.4f}（n={len(int_cv)} 组合；I≡0 为 0）', flush=True)
        run_int(trc, args.epochs_int, train=True)
        int_trained = True

    # ── 预测测试条件 ──
    te = ds.split_mask('test')
    test_conds = [c for c in np.unique(ds.conditions[te]) if c != 'ctrl']
    model.eval()
    model.clear_cache()
    with torch.no_grad():
        h = model.encode(F_t, graphs)
        unseen = [g for g in range(ds.n_genes) if not valid[g]]
        if unseen:
            ug = torch.as_tensor(unseen, device=dev)
            um = torch.as_tensor(M[unseen], device=dev).float() if not args.no_mask else None
            acc = np.zeros((len(unseen), ds.n_hvg), np.float32)
            for mm_ in models:
                mm_.eval()
                mm_.clear_cache()
                hh = mm_.encode(F_t, graphs)
                acc += mm_.gene_response(hh, ug, um, F=F_t).cpu().numpy()
            dh_unseen = acc / len(models)
            if args.calib:
                # 幅度校准（与 CARE 同口径，train-only）：把未见基因预测的平均幅度
                # 对齐训练集"对照→扰动"整体位移 |O_pert − μ_ctrl|。
                # 多基因相加时相对幅度会直接影响方向，故必须校准。
                tgt = float(np.linalg.norm(pert - ctrl))
                cur = float(np.mean(np.linalg.norm(dh_unseen, axis=1)))
                s_ = tgt / max(cur, 1e-12)
                dh_unseen = dh_unseen * s_
                print(f'  幅度校准: |O_pert−μ_ctrl|={tgt:.4f} / 未见基因均值={cur:.4f} → ×{s_:.3f}',
                      flush=True)
            if args.blend_w < 1.0:
                # 与 CARE 检索混合：两者都是 train-only 的"未见基因"预测，
                # 混合可在模型与固定核之间取长补短（step0f 实测混合优于任一单独）
                ret = PrunedRetrievalModel(ds, EMB, k=15, calib=True)
                dr = np.stack([ret.delta_hat[g] for g in unseen])
                dh_unseen = args.blend_w * dh_unseen + (1 - args.blend_w) * dr
                print(f'  未见基因预测混合: w={args.blend_w}（模型）/{1 - args.blend_w:.1f}（检索）',
                      flush=True)
            dmap = {g: dh_unseen[a] for a, g in enumerate(unseen)}
        else:
            dmap = {}
    rows_p, rows_g = [], []
    for c in test_conds:
        mm = te & (ds.conditions == c)
        if int(mm.sum()) < 5:
            continue
        gs = [ds.gene2idx[g] for g in c.split('+') if g != 'ctrl']
        dh = np.zeros(ds.n_hvg, np.float32)
        for g in gs:
            dh = dh + (bank[g] if valid[g] else dmap[g])
        if len(gs) == 2 and int_trained:
            with torch.no_grad():
                scal = torch.as_tensor(pair_scalars(bank[gs[0]], bank[gs[1]])[None], device=dev)
                ii = torch.as_tensor([gs[0]], device=dev)
                jj = torch.as_tensor([gs[1]], device=dev)
                dh = dh + model.interaction_batch(h, ii, jj, scal)[0].cpu().numpy()
        n = sum(1 for g in gs if valid[g])
        rows_p.append([c, n] + (ctrl + dh).tolist())
        rows_g.append([c, n] + ds.adata.X[mm].mean(0).tolist())
    cols = ['condition', 'n_train'] + list(ds.gene_names)
    pd.DataFrame(rows_p, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'{display}_{args.seed}_{tag}_post-pred.csv'), index=False)
    pd.DataFrame(rows_g, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'{display}_{args.seed}_{tag}_post-gt.csv'), index=False)

    recs = []
    for i, c in enumerate([r[0] for r in rows_p]):
        gs = [g for g in c.split('+') if g != 'ctrl']
        gi = [ds.gene2idx[g] for g in gs]
        n = sum(1 for x in gi if valid[x])
        dt = np.asarray(rows_g[i][2:], np.float64) - ctrl
        dp = np.asarray(rows_p[i][2:], np.float64) - ctrl
        de20 = np.argsort(np.abs(dt))[-20:]
        recs.append(dict(cond=c, kind='1-gene' if len(gi) == 1 else '2-gene', n=n,
                         corr_all=pc(dp, dt),
                         corr_all_allpert=pc(dp + (ctrl - pert), dt + ctrl - pert),
                         mse_20de=float(np.mean((dp[de20] - dt[de20]) ** 2))))
    df = pd.DataFrame(recs)
    print(f'\n===== 内联评估 {tag} seed{args.seed}（{len(df)} 条件）=====')
    strata = {}
    for lab, m in [('2-gene all', df.kind == '2-gene'),
                   ('0-seen', (df.kind == '2-gene') & (df.n == 0)),
                   ('1-seen', (df.kind == '2-gene') & (df.n == 1)),
                   ('2-seen', (df.kind == '2-gene') & (df.n == 2)),
                   ('1-gene', df.kind == '1-gene')]:
        s = df[m]
        if len(s):
            strata[lab] = dict(n=len(s), corr_all_allpert=float(s.corr_all_allpert.mean()),
                               corr_all=float(s.corr_all.mean()),
                               mse_20de=float(s.mse_20de.mean()))
            print(f'  {lab:<11} n={len(s):>4}  corr_all_allpert={s.corr_all_allpert.mean():.4f}  '
                  f'corr_all={s.corr_all.mean():.4f}  mse_20de={s.mse_20de.mean():.4f}')
    df.to_csv(os.path.join(OUT_DIR, f'{display}_{args.seed}_{tag}_inline_eval.csv'), index=False)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with open(os.path.join(OUT_DIR, f'{display}_{args.seed}_{tag}_meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), n_param=int(nparam), rank=int(r),
                       n_meas=int(len(meas)), n_train_combo=len(trc), mask_cov20=float(np.mean(cov20)),
                       cv_gene=dict(primef1=float(cv_corr.mean()), cos3=float(cv_cos.mean()),
                                    global_mean=float(cv_gm.mean()),
                                    ridge=float(cv_ridge.mean())),
                       cv_inter=float(np.mean(int_cv)) if int_cv else None,
                       strata=strata, secs=round(time.time() - t0, 1)),
                  f, ensure_ascii=False, indent=2)
    print(f'完成，用时 {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

"""PRIME-F 训练 + 预测 + 内联评估入口。

用法示例:
  python -m prime.train --dataset norman2019 --seed 0 --device cuda:0 \
      --method prime_f --epochs 15 --lambda-go 0.2

输出:
  results/{Dataset}_{seed}_{method}_post-pred.csv / _post-gt.csv
  results/{Dataset}_{seed}_{method}_eval.csv
  checkpoints/{Dataset}_{method}_seed{seed}.pt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prime.config import DATA_DIR, OUT_DIR, CKPT_DIR, GRAPH_DIR, \
    PPI_LINKS, PPI_ALIASES, GO_OBO, GO_GAF, DEFAULTS
from prime.data.dataset import PertDataset
from prime.graph.build import build_ppi_graph, build_coexpress_graph, \
    build_go_bipartite
from prime.model.prime_f import PRIMEF

DATASET_MAP = {
    'norman2019': ('norman2019', 'Norman2019'),
    'adamson2016': ('adamson2016', 'Adamson2016'),
    'reploglek562': ('replogle_k562', 'ReplogleK562'),
    'dixitcombo': ('DixitCombo', 'DixitCombo'),
}


def load_graphs(dataset, seed, args):
    """构建（或读缓存）三张先验图（基于扩展基因空间）。"""
    gene_names = dataset.ext_gene_names
    key = '_'.join(gene_names[:3]) + f'_{len(gene_names)}'
    # PPI
    ppi_cache = os.path.join(GRAPH_DIR, f'ppi_{key}_{args.ppi_cutoff}.pt')
    if os.path.exists(ppi_cache) and not args.rebuild_graphs:
        ppi_ei, ppi_ew = torch.load(ppi_cache)
    else:
        ppi_ei, ppi_ew, _, _ = build_ppi_graph(
            gene_names, PPI_LINKS, PPI_ALIASES, cutoff=args.ppi_cutoff)
        torch.save((ppi_ei, ppi_ew), ppi_cache)
    # 共表达（依赖 split seed）
    co_cache = os.path.join(GRAPH_DIR, f'coexpr_{key}_{seed}.pt')
    if os.path.exists(co_cache) and not args.rebuild_graphs:
        co_ei, co_ew = torch.load(co_cache)
    else:
        co_ei, co_ew, _ = build_coexpress_graph(
            dataset, threshold=args.coexpr_threshold, k=args.coexpr_k)
        torch.save((co_ei, co_ew), co_cache)
    # GO 二部图
    go_ei, n_terms, go_membership = None, 0, None
    if args.use_go:
        go_cache = os.path.join(GRAPH_DIR, f'gobip_{key}_t4000_v2.pt')
        if os.path.exists(go_cache) and not args.rebuild_graphs:
            go_ei, n_terms, go_membership = torch.load(go_cache)
        else:
            go_ei, n_terms, go_membership = build_go_bipartite(
                gene_names, GO_OBO, GO_GAF,
                min_genes_per_term=5, max_terms=4000)
            torch.save((go_ei, n_terms, go_membership), go_cache)
    return co_ei, co_ew, ppi_ei, ppi_ew, go_ei, n_terms, go_membership


def seen_count(dataset, cond, train_conds):
    gs = [g for g in cond.split('+') if g != 'ctrl']
    return sum(1 for g in gs if f'{g}+ctrl' in train_conds
               or f'ctrl+{g}' in train_conds)


def evaluate_conditions(dataset, preds, ctrl_mean, pert_mean):
    """逐条件评估 corr_all / corr_all_allpert / corr_20de / mse_20de。"""
    rows = []
    for c, p in preds.items():
        m = (dataset.split == 'test') & (dataset.conditions == c)
        if m.sum() == 0:
            continue
        gt = dataset.adata.X[m].mean(axis=0)
        def pc(a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            if np.std(a) < 1e-10 or np.std(b) < 1e-10:
                return 0.0
            return float(pearsonr(a, b)[0])
        de = np.argsort(np.abs(gt - ctrl_mean))[-20:]
        rows.append(dict(
            condition=c,
            corr_all=pc(p - ctrl_mean, gt - ctrl_mean),
            corr_all_allpert=pc(p - pert_mean, gt - pert_mean),
            corr_20de=pc((p - ctrl_mean)[de], (gt - ctrl_mean)[de]),
            mse_20de=float(np.mean(((p - ctrl_mean)[de] - (gt - ctrl_mean)[de]) ** 2)),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='norman2019')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', default='prime_f')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=DEFAULTS['epochs'])
    ap.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    ap.add_argument('--batch', type=int, default=DEFAULTS['batch'])
    ap.add_argument('--hidden', type=int, default=DEFAULTS['hidden'])
    ap.add_argument('--k-sparse', type=int, default=DEFAULTS['k_sparse'])
    ap.add_argument('--lambda-ppi', type=float, default=DEFAULTS['lambda_ppi'])
    ap.add_argument('--lambda-go', type=float, default=DEFAULTS['lambda_go'])
    ap.add_argument('--lambda-d', type=float, default=0.5)
    ap.add_argument('--num-pert-ppi-layers', type=int, default=1)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--lambda-ppi-learnable', type=int, default=1)
    ap.add_argument('--lambda-go-learnable', type=int, default=1)
    ap.add_argument('--use-ppi', type=int, default=1)
    ap.add_argument('--use-coexpr', type=int, default=1)
    ap.add_argument('--use-go', type=int, default=1)
    ap.add_argument('--use-alpha', type=int, default=1)
    ap.add_argument('--use-pert-ppi', type=int, default=1)
    ap.add_argument('--use-pert-go', type=int, default=0)
    ap.add_argument('--lambda-go-d', type=float, default=0.5)
    ap.add_argument('--attn-diff', type=int, default=0)
    ap.add_argument('--per-gene-decode', type=int, default=0)
    ap.add_argument('--aux-response', type=int, default=0)
    ap.add_argument('--aux-weight', type=float, default=0.1)
    ap.add_argument('--torch-seed', type=int, default=None,
                    help='随机初始化/batch 打乱种子（默认与 --seed 相同；用于集成多样性）')
    ap.add_argument('--resp-head', type=int, default=0,
                    help='响应对齐头: δ̂_g=tanh(W·d_g) 接入解码器（bioRxiv 2026.07.24 机制）')
    ap.add_argument('--resp-aux-weight', type=float, default=0.02)
    ap.add_argument('--resp-profile', type=int, default=0,
                    help='对齐头输入改用确定性 GO 功能谱（外部描述符, 不依赖学习嵌入）')
    ap.add_argument('--diff-topk', type=int, default=0,
                    help='扰动扩散图每基因 STRING top-k 稀疏化（0=全图）')
    ap.add_argument('--diff-goj', type=int, default=0,
                    help='扰动扩散图改用 GO-Jaccard top-k 相似图（k 值，0=关闭）')
    ap.add_argument('--diff-union', type=int, default=0,
                    help='扩散图 = PPI 全图 ∪ GO-Jaccard top-k 图（1=开启）')
    ap.add_argument('--diff-nores', type=int, default=0,
                    help='扰动扩散无残差（纯邻居聚合, GEARS 式传递）')
    ap.add_argument('--mask-train', type=int, default=0,
                    help='v22: 训练时屏蔽扰动基因自身嵌入（强制走先验路径）')
    ap.add_argument('--mask-unmeasured', type=int, default=0,
                    help='v22: 推理时屏蔽"无单基因测量"基因的嵌入')
    ap.add_argument('--mask-p', type=float, default=0.3,
                    help='v22: 对有测量基因的额外屏蔽概率')
    ap.add_argument('--retrieval', type=int, default=0,
                    help='v23: 检索式响应迁移（注意力聚合已测单基因响应）')
    ap.add_argument('--ret-prior-k', type=int, default=0,
                    help='v32: 检索注意力叠加 STRING+GO top-k 相似度先验')
    ap.add_argument('--ret-prior-w', type=float, default=1.0)
    ap.add_argument('--ppi-cutoff', type=int, default=DEFAULTS['ppi_score_cutoff'])
    ap.add_argument('--coexpr-threshold', type=float, default=DEFAULTS['coexpr_threshold'])
    ap.add_argument('--coexpr-k', type=int, default=DEFAULTS['coexpr_k'])
    ap.add_argument('--rebuild-graphs', action='store_true')
    ap.add_argument('--predict-only', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--data-dir', default=DATA_DIR)
    args = ap.parse_args()

    torch.manual_seed(args.torch_seed if args.torch_seed is not None else args.seed)
    np.random.seed(args.seed)
    dev = args.device
    subdir, display = DATASET_MAP[args.dataset]
    h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset}_{args.seed}.h5ad')
    if not os.path.exists(h5ad):  # replogle 只有 seed0 命名不同
        h5ad = os.path.join(args.data_dir, subdir, f'{args.dataset.lower()}_{args.seed}.h5ad')
    print(f'[PRIME-F] dataset={display} seed={args.seed} h5ad={h5ad}')

    ds = PertDataset(h5ad, seed=args.seed, device=dev)
    print(f'  cells={ds.adata.n_obs} genes={ds.n_genes} '
          f'conds={np.unique(ds.conditions).size}')

    ctrl_mean = ds.ctrl_mean('train')
    pert_mean = ds.pert_centroid('train')
    train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]))
    test_conds = [c for c in np.unique(ds.conditions[ds.split_mask('test')])
                  if c != 'ctrl']
    val_conds = [c for c in np.unique(ds.conditions[ds.split_mask('val')])
                 if c != 'ctrl']
    print(f'  train/val/test 条件: {len(train_conds)}/{len(val_conds)}/{len(test_conds)}')

    # 图
    co_ei, co_ew, ppi_ei, ppi_ew, go_ei, n_terms, go_membership = load_graphs(ds, args.seed, args)
    if not args.use_ppi:
        ppi_ei, ppi_ew = None, None
    if not args.use_coexpr:
        co_ei, co_ew = None, None
    if not args.use_go:
        go_ei, n_terms = None, 0
    # 扰动空间扩散图（可选 top-k 稀疏化 / GO-Jaccard 相似图）
    diff_ei, diff_ew = None, None
    if args.diff_topk > 0 and ppi_ei is not None:
        from prime.graph.build import build_topk_ppi_graph
        diff_ei, diff_ew = build_topk_ppi_graph(ppi_ei, ppi_ew, k=args.diff_topk)
        print(f'  扰动扩散图: STRING top-{args.diff_topk} 稀疏化, 边数={diff_ei.shape[1]}')
    if args.diff_goj > 0 and go_membership is not None:
        from prime.graph.build import build_go_jaccard_graph
        goj_ei, goj_ew = build_go_jaccard_graph(go_membership, k=args.diff_goj)
        if args.diff_union and ppi_ei is not None:
            # PPI 全图 ∪ GO-Jaccard: GO 边权重 1.0, PPI 边权重 STRING/1000
            diff_ei = torch.cat([ppi_ei, goj_ei], dim=1)
            diff_ew = torch.cat([ppi_ew, torch.ones(goj_ei.shape[1])], dim=0)
            print(f'  扰动扩散图: PPI∪GO-Jaccard, 边数={diff_ei.shape[1]}')
        else:
            diff_ei, diff_ew = goj_ei, goj_ew
            print(f'  扰动扩散图: GO-Jaccard top-{args.diff_goj}, 边数={diff_ei.shape[1]}')
    print(f'  边数: coexpr={0 if co_ei is None else co_ei.shape[1]} '
          f'ppi={0 if ppi_ei is None else ppi_ei.shape[1]} go_terms={n_terms}')

    # α 统计
    topk, has_single, delta = ds.single_gene_stats(k_sparse=args.k_sparse)
    if not args.use_alpha:
        topk, has_single = None, None
    print(f'  有单基因训练数据的基因: {int(has_single.sum()) if has_single is not None else 0}')

    model = PRIMEF(
        num_genes=ds.n_genes, hidden=args.hidden,
        coexpr_ei=co_ei, coexpr_ew=co_ew,
        ppi_ei=ppi_ei, ppi_ew=ppi_ew,
        go_ei=go_ei, n_go_terms=n_terms,
        topk=topk, has_single_gene_data=has_single,
        k_sparse=args.k_sparse, num_output=ds.n_hvg,
        lambda_ppi=args.lambda_ppi, lambda_go=args.lambda_go,
        lambda_ppi_learnable=bool(args.lambda_ppi_learnable),
        lambda_go_learnable=bool(args.lambda_go_learnable),
        lambda_d=args.lambda_d, num_pert_ppi_layers=args.num_pert_ppi_layers,
        use_pert_ppi=bool(args.use_pert_ppi), use_pert_go=bool(args.use_pert_go),
        lambda_go_d=args.lambda_go_d,
        attn_diff=bool(args.attn_diff), per_gene_decode=bool(args.per_gene_decode),
        aux_response=bool(args.aux_response), aux_weight=args.aux_weight,
        diff_ei=diff_ei, diff_ew=diff_ew, diff_nores=bool(args.diff_nores),
        resp_head=bool(args.resp_head), resp_aux_weight=args.resp_aux_weight,
        resp_profile=bool(args.resp_profile),
        prior_profile=(go_membership if args.resp_profile else None),
        prior_dim=(go_membership.shape[1] if args.resp_profile and go_membership is not None else 0),
        mask_train=bool(args.mask_train), mask_unmeasured=bool(args.mask_unmeasured),
        mask_p=args.mask_p, retrieval=bool(args.retrieval),
        ret_prior_k=args.ret_prior_k, ret_prior_w=args.ret_prior_w,
    )
    if args.retrieval:
        # 检索库: 训练集实测单基因响应（未测为 0）
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        model.set_delta_bank(bank, has_single)
    if args.retrieval and args.ret_prior_k > 0:
        # v32: STRING+GO 相似度 top-k 作为注意力先验
        from prime.graph.build import build_topk_ppi_graph
        K = args.ret_prior_k
        sw = {}
        for s_, d_, w_ in zip(ppi_ei[0].tolist(), ppi_ei[1].tolist(), ppi_ew.tolist()):
            sw.setdefault(s_, {})[d_] = sw.setdefault(s_, {}).get(d_, 0.0) + 0.35 * w_
        if go_membership is not None:
            memf = go_membership.float()
            inter = memf @ memf.t(); rs = memf.sum(1, keepdim=True)
            union = rs + rs.t() - inter
            sim = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
            for i in range(sim.shape[0]):
                top = torch.topk(sim[i], K)
                for v, s__ in zip(top.indices.tolist(), top.values.tolist()):
                    if s__ > 0.02:
                        sw.setdefault(i, {})[v] = sw.setdefault(i, {}).get(v, 0.0) + 0.65 * s__
        idx = np.zeros((ds.n_genes, K), dtype=np.int64)
        wts = np.zeros((ds.n_genes, K), dtype=np.float32)
        for i in range(ds.n_genes):
            lst = sorted(sw.get(i, {}).items(), key=lambda x: -x[1])[:K]
            for j, (v, w_) in enumerate(lst):
                idx[i, j] = v; wts[i, j] = np.log1p(w_)
        model.set_ret_prior(idx, wts)
        print(f'检索先验: top-{K}, 平均有效邻居 {(wts > 0).sum(1).mean():.1f}')
    if args.resp_head and topk is not None:
        # 响应对齐监督目标（去模板的扰动特异分量，参考 bioRxiv 2026.07.24 分解框架）:
        # tgt_g = (δ_g − template) / max|·|，template = pert_mean − ctrl_mean
        template = pert_mean - ctrl_mean
        resp_tgt = np.zeros((ds.n_genes, ds.n_hvg), dtype=np.float32)
        for g in range(ds.n_genes):
            if has_single[g]:
                row = delta[g] - template
                norm = np.max(np.abs(row)) + 1e-6
                resp_tgt[g] = row / norm
        model.set_resp_target(resp_tgt, has_single)
    if args.aux_response and topk is not None:
        # 每个有单基因数据的基因: top-K 响应签名（单位范数）
        sig = np.zeros((ds.n_genes, args.k_sparse), dtype=np.float32)
        for g in range(ds.n_genes):
            if has_single[g]:
                row = delta[g][topk[g]]
                norm = np.linalg.norm(row) + 1e-6
                sig[g] = row / norm
        model.set_aux_target(sig, has_single)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  参数量: {n_params:,}')

    ckpt_path = os.path.join(CKPT_DIR, f'{display}_{args.method}_seed{args.seed}.pt')
    ckpt_last = ckpt_path.replace('.pt', '_last.pt')

    if not args.predict_only:
        # ── 训练 ────────────────────────────────────────────────
        X_tr, Y_tr, G_tr, M_tr = ds.build_tensors('train', ctrl_pair_seed=args.seed)
        print(f'  训练样本: {X_tr.shape[0]}')

        opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
        best_val = -1.0
        start_epoch = 0
        if args.resume and os.path.exists(ckpt_last):
            sd = torch.load(ckpt_last, map_location=dev)
            model.load_state_dict(sd['model'])
            opt.load_state_dict(sd['opt'])
            start_epoch = sd['epoch']
            best_val = sd.get('best_val', -1.0)
            print(f'  断点续训: 从 epoch {start_epoch} 继续 (best_val={best_val:.4f})')
        elif args.resume and os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=dev))
            print('  从 best checkpoint 权重初始化，继续训练')
        ctrl_x = torch.tensor(ctrl_mean, dtype=torch.float32, device=dev)

        for epoch in range(start_epoch, args.epochs):
            import time as _t
            t0 = _t.time()
            model.train()
            perm = torch.randperm(X_tr.shape[0], device=dev)
            total, nb = 0.0, 0
            for s in range(0, X_tr.shape[0], args.batch):
                idx = perm[s:s + args.batch]
                mask_ids = None
                if args.mask_train:
                    gb = G_tr[idx]
                    gset = torch.unique(gb[gb >= 0])
                    hs = torch.as_tensor(has_single, device=dev)[gset]
                    mask_ids = gset[~hs]                       # 未测量基因一律屏蔽
                    measured = gset[hs]
                    if len(measured):
                        keep = torch.rand(len(measured), device=dev) < args.mask_p
                        mask_ids = torch.cat([mask_ids, measured[keep]])
                pred = model(X_tr[idx], G_tr[idx], M_tr[idx], mask_ids=mask_ids)
                loss = F.mse_loss(pred, Y_tr[idx])
                if model._aux is not None:
                    loss = loss + args.aux_weight * model._aux
                if model._resp_aux is not None:
                    loss = loss + args.resp_aux_weight * model._resp_aux
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_value_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(idx); nb += len(idx)
            sched.step()

            model.eval()
            with torch.no_grad():
                preds_val = {}
                for c in val_conds:
                    gs = ds._parse(c)
                    preds_val[c] = model.predict_condition(ctrl_x, gs).cpu().numpy()
                from prime.data.dataset import val_metric
                vs = val_metric(ds, val_conds, preds_val, ref='ctrl')
            print(f'Epoch {epoch + 1:2d}: loss={total / max(nb, 1):.4f} '
                  f'val_corr={vs:.4f} ({_t.time() - t0:.0f}s)')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                        'epoch': epoch + 1, 'best_val': best_val}, ckpt_last)
            if vs > best_val:
                best_val = vs
                torch.save(model.state_dict(), ckpt_path)
        print(f'  最佳 val corr: {best_val:.4f}')

    # ── 预测测试条件 ──────────────────────────────────────────────
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=dev))
    model.eval()
    ctrl_x = torch.tensor(ctrl_mean, dtype=torch.float32, device=dev)
    preds, gts, ntr = {}, {}, {}
    with torch.no_grad():
        for c in tqdm(test_conds, desc='predict'):
            gs = ds._parse(c)
            preds[c] = model.predict_condition(ctrl_x, gs).cpu().numpy()
            m = (ds.split == 'test') & (ds.conditions == c)
            gts[c] = ds.adata.X[m].mean(axis=0)
            ntr[c] = seen_count(ds, c, train_conds)

    cols = ['condition', 'n_train'] + list(ds.gene_names)
    rows_p = [[c, ntr[c]] + preds[c].tolist() for c in test_conds]
    rows_g = [[c, ntr[c]] + gts[c].tolist() for c in test_conds]
    pd.DataFrame(rows_p, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.method}_post-pred.csv'),
        index=False)
    pd.DataFrame(rows_g, columns=cols).to_csv(
        os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.method}_post-gt.csv'),
        index=False)

    # ── 内联评估 ──────────────────────────────────────────────────
    edf = evaluate_conditions(ds, preds, ctrl_mean, pert_mean)
    edf['n_train'] = [ntr[c] for c in edf['condition']]
    edf['one_gene'] = ['1-gene' if ('ctrl' in c or '+' not in c) else '2-gene'
                       for c in edf['condition']]
    edf.to_csv(os.path.join(OUT_DIR, f'{display}_{args.seed}_{args.method}_eval.csv'),
               index=False)
    print(f'\n===== {display} seed={args.seed} {args.method} =====')
    for name, sub in [('2-gene all', edf[edf.one_gene == '2-gene']),
                      ('1-gene', edf[edf.one_gene == '1-gene'])]:
        if len(sub):
            print(f'{name:>10}: n={len(sub):3d}  corr_all={sub.corr_all.mean():.4f}  '
                  f'corr_all_allpert={sub.corr_all_allpert.mean():.4f}  '
                  f'corr_20de={sub.corr_20de.mean():.4f}  mse_20de={sub.mse_20de.mean():.4f}')
    for n in sorted(edf[edf.one_gene == '2-gene'].n_train.unique()):
        sub = edf[(edf.one_gene == '2-gene') & (edf.n_train == n)]
        print(f'  2-gene {n}-seen  : n={len(sub):3d}  corr_all_allpert={sub.corr_all_allpert.mean():.4f}')
    print(f'完成: {display}_{args.seed}_{args.method}')


if __name__ == '__main__':
    main()

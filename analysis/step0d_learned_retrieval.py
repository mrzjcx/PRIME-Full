"""Step 0d：0-seen 路线的第二道闸门 —— "学习式检索"与共表达特征（只读，train-only）。

Step 0/0b 已判负的路径：
  · 直接用 STRING node2vec 嵌入做线性/低秩回归预测未见基因响应 → 显著差于固定 cos³ 核
  · 固定 cos³ 核本身与"全局均值"无显著差别（0.43 vs 0.46）
但 oracle 最佳单邻居 = 0.64 → **差异存在，只是固定嵌入找不到它**。

本脚本检验两条替代路径：
  (A) 共表达特征：用训练集细胞的基因-基因相关谱作为知识特征（覆盖全部基因，含无 STRING 嵌入者）
  (B) 学习式检索：先用闭式 ridge 把知识特征映射到响应低秩空间 ĉ_g，
      再在 ĉ 空间做**检索**（取邻居实测 δ 的加权平均），而不是直接输出 ĉ
      —— 检索是方差缩减，直接回归是方差放大
  (C) 进一步：在"预测系数 ĉ"与"邻居实测系数 c_j"之间同时用 cos 加权 + 学习式相似度

评估：与 Step 0 相同的留一已测基因协议（n=68），对标 cos³ 核 / 全局均值 / oracle 单邻居。
用法: python3 -u analysis/step0d_learned_retrieval.py --seeds 0 1 2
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

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
H5 = os.path.join(DATA_DIR, 'norman2019', 'norman2019_{seed}.h5ad')


def pc(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(pearsonr(a, b)[0])


def r2(a_true, a_pred):
    a_true, a_pred = np.asarray(a_true, float), np.asarray(a_pred, float)
    ss = float(((a_true - a_true.mean()) ** 2).sum())
    return 0.0 if ss < 1e-12 else float(1.0 - ((a_true - a_pred) ** 2).sum() / ss)


def zscore_norm(X, valid_rows=None):
    X = np.asarray(X, np.float64)
    Xs = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    return Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--pc-dim', type=int, default=64)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'step0'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import h5py
    summary, allrows = {}, []
    for seed in args.seeds:
        print(f'\n{"=" * 78}\n### seed {seed}\n{"=" * 78}', flush=True)
        ds = PertDataset(H5.format(seed=seed), seed=seed, device='cpu')
        ctrl = ds.ctrl_mean('train')
        tr = ds.split_mask('train')
        _, valid, delta = ds.single_gene_stats(k_sparse=100, min_cells=5)
        bank = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        meas = np.where(valid)[0]

        # ── 特征 1: STRING node2vec ──
        E = np.zeros((ds.n_genes, 64), np.float32)
        hit = 0
        with h5py.File(EMB, 'r') as f:
            for i, g in enumerate(ds.ext_gene_names):
                if g in f:
                    E[i] = np.asarray(f[g][:], dtype=np.float32).reshape(-1)[:64]
                    hit += 1
        no_emb = np.linalg.norm(E, axis=1) < 1e-9
        Es = (E - E.mean(0, keepdims=True)) / (E.std(0, keepdims=True) + 1e-6)
        Es[no_emb] = 0.0                       # 先 z-score 再清零（顺序与 pruned_model 一致）
        En = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-9)

        # ── 特征 2: 共表达谱（只用训练集细胞，无监督、无标签泄漏）──
        # C = Z^T Z / n = V (S²/n) V^T  → 取 V 的前 k 列作为"共表达主坐标"，避免构造 5045² 矩阵
        Xtr = ds.adata.X[tr]
        if Xtr.shape[0] > 4000:                    # 控制内存/时间
            rs = np.random.RandomState(0)
            Xtr = Xtr[rs.choice(Xtr.shape[0], 4000, replace=False)]
        Z = (Xtr - Xtr.mean(0, keepdims=True)) / (Xtr.std(0) + 1e-8)
        _, S, Vt_c = np.linalg.svd(Z, full_matrices=False)
        k_pc = min(args.pc_dim, Vt_c.shape[0])
        # Z = U diag(S) Vt，Z 为 [n_cells, n_genes]；C = Z^T Z/n = V diag(S^2/n) V^T
        # 基因侧坐标 = V[:, :k] · S[:k]/sqrt(n)，V = Vt.T -> 形状 [n_genes, k]
        Fco_full = Vt_c[:k_pc].T * (S[:k_pc] / np.sqrt(Z.shape[0]))
        Fco = np.zeros((ds.n_genes, k_pc), np.float64)
        Fco[:ds.n_hvg] = Fco_full
        zero_co = np.linalg.norm(Fco, axis=1) < 1e-12
        Cs = (Fco - Fco.mean(0, keepdims=True)) / (Fco.std(0, keepdims=True) + 1e-6)
        Cs[zero_co] = 0.0
        Con = Cs / (np.linalg.norm(Cs, axis=1, keepdims=True) + 1e-9)

        # ── 响应低秩基（只用已测基因，无标签泄漏到未见基因）──
        Bm = bank[meas]
        Vt_r = np.linalg.svd(Bm - Bm.mean(0, keepdims=True), full_matrices=False)[2][:args.rank]
        Cm = (bank - Bm.mean(0)) @ Vt_r.T          # [n_genes, r] 已测基因的真实系数

        rows = []
        for g in meas:
            others = np.array([h for h in meas if h != g])
            B, tru = bank[others], bank[g]
            gmean = B.mean(0)

            def kern_retrieve(space):
                sim = space[others] @ space[g]
                top = np.argsort(-sim)[:args.k]
                w = np.clip(sim[top], 0, None) ** 3
                return (B[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean

            d_cos = kern_retrieve(En)
            d_co = kern_retrieve(Con)

            # 学习式检索：ridge(特征 → 响应系数) 然后**在系数空间检索**
            rec = {}
            for tag, feat in (('emb', En), ('co', Con), ('both', np.hstack([En, Con]))):
                F = np.hstack([feat[others], np.ones((len(others), 1))])
                Yc = (B - Bm.mean(0)) @ Vt_r.T
                lam = 10.0
                W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Yc)
                chat = np.hstack([feat[g], [1.0]]) @ W            # 预测系数 [r]
                # (i) 直接输出（M3b 口径）
                d_dir = chat @ Vt_r + Bm.mean(0)
                # (ii) 在系数空间检索：与邻居的**实测**系数比相似度
                sim = (Yc @ chat) / (np.linalg.norm(Yc, axis=1) * np.linalg.norm(chat) + 1e-12)
                top = np.argsort(-sim)[:args.k]
                w = np.clip(sim[top], 0, None) ** 3
                d_ret = (B[top] * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-9 else gmean
                rec[f'corr_dir_{tag}'] = pc(d_dir, tru)
                rec[f'corr_ret_{tag}'] = pc(d_ret, tru)
                rec[f'r2_ret_{tag}'] = r2(tru, d_ret)
            # oracle 单邻居
            cors = np.array([pc(B[j], tru) for j in range(len(others))])
            d_or = B[int(np.argmax(cors))]
            rows.append(dict(gene=ds.ext_gene_names[g],
                             corr_cos=pc(d_cos, tru), r2_cos=r2(tru, d_cos),
                             corr_co=pc(d_co, tru), r2_co=r2(tru, d_co),
                             corr_gm=pc(gmean, tru), r2_gm=r2(tru, gmean),
                             corr_oracle=pc(d_or, tru), **rec))
        df = pd.DataFrame(rows)
        allrows.append(df.assign(seed=seed))
        cols = [('cos³ 核 (STRING)', 'corr_cos'), ('cos³ 核 (共表达)', 'corr_co'),
                ('全局均值', 'corr_gm'),
                ('直接回归 emb', 'corr_dir_emb'), ('直接回归 co', 'corr_dir_co'),
                ('直接回归 both', 'corr_dir_both'),
                ('学习式检索 emb', 'corr_ret_emb'), ('学习式检索 co', 'corr_ret_co'),
                ('学习式检索 both', 'corr_ret_both'),
                ('oracle 单邻居', 'corr_oracle')]
        print(f'  {"方法":<20} {"mean corr":>10} {"median":>9} {"mean R²":>9}')
        for name, col in cols:
            r2col = col.replace('corr_', 'r2_')
            r2v = df[r2col].mean() if r2col in df else np.nan
            print(f'  {name:<20} {df[col].mean():>10.4f} {df[col].median():>9.4f} {r2v:>9.4f}')
        for a, b in (('corr_ret_both', 'corr_cos'), ('corr_ret_co', 'corr_cos'),
                     ('corr_ret_both', 'corr_gm'), ('corr_ret_emb', 'corr_cos')):
            d = df[a] - df[b]
            p = wilcoxon(d).pvalue if len(d) > 5 else np.nan
            print(f'  配对 {a} vs {b}: Δ={d.mean():+.4f} p={p:.4g}')
        summary[f'seed{seed}'] = {k: float(df[v].mean()) for k, v in cols}
        del ds, Z, Xtr
        gc.collect()

    pd.concat(allrows).to_csv(os.path.join(args.out, 'step0d_learned_retrieval.csv'), index=False)
    with open(os.path.join(args.out, 'step0d_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n完成 → {args.out}/')


if __name__ == '__main__':
    main()

"""审计 3: 检索到的 Δ 是否对"具体基因"特异？(与随机基因平均对照)
   A) 库中已测基因两两 Δ 的余弦相似度（若都高度相似 → 库本身几乎无基因特异性）
   B) 未见基因: real-kNN 检索 Δ vs 随机 15 个已测基因平均 Δ 的余弦相似度
"""
import os, sys, glob, warnings, numpy as np, torch
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR
ds = PertDataset(f'{DATA_DIR}/norman2019/norman2019_0.h5ad', seed=0, device='cpu')
N, No = ds.n_genes, ds.n_hvg
_, valid, delta = ds.single_gene_stats(k_sparse=100)
B = np.nan_to_num(delta, nan=0.).astype(np.float32); M = np.where(valid)[0]
Bn = B[M] / (np.linalg.norm(B[M], axis=1, keepdims=True) + 1e-9)
S = Bn @ Bn.T
iu = np.triu_indices(len(M), 1)
print(f'[A] 库内 {len(M)} 个已测基因的 Δ 两两余弦: mean={S[iu].mean():.3f} median={np.median(S[iu]):.3f} '
      f'frac>0.5 = {(S[iu]>0.5).mean():.3f}  frac<0 = {(S[iu]<0).mean():.3f}', flush=True)
# kNN retrieval in STRING emb space for unseen (test-only) genes
import h5py
X = np.zeros((N, 64), np.float32)
with h5py.File('ref-code/SLIM/data/gene_string_embeddings.v0.3.h5') as f:
    for i, g in enumerate(ds.ext_gene_names):
        if g in f: X[i] = np.asarray(f[g][:], dtype=np.float32)
Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
tr = ds.split_mask('train'); te = ds.split_mask('test')
trc = set(np.unique(ds.conditions[tr]).tolist())
unseen = sorted({g for c in np.unique(ds.conditions[te]) for g in c.split('+')
                 if g != 'ctrl' and ds.gene2idx.get(g, -1) >= 0
                 and not (f'{g}+ctrl' in trc or f'ctrl+{g}' in trc)})
if True:
    rng = np.random.RandomState(5)
    cos_real, cos_rand = [], []
    for g in unseen:
        gi = ds.gene2idx[g]
        if np.linalg.norm(Xn[gi]) < 1e-6: continue
        sm = (B[M] / (np.linalg.norm(B[M], axis=1, keepdims=True) + 1e-9)) @ np.zeros(No) if False else None
        sim = Xn[M] @ Xn[gi]; tp = np.argsort(-sim)[:15]; w = np.clip(sim[tp], 0, None) ** 3
        real = (B[M][tp] * w[:, None]).sum(0); real = real / (np.linalg.norm(real) + 1e-9)
        rd = rng.choice(len(M), 15, replace=False)
        # average of random measured responses (equal weights)
        rnd = B[M][rd].mean(0); rnd = rnd / (np.linalg.norm(rnd) + 1e-9)
        cos_real.append(float(real @ rnd))
        # also: similarity between two independent random averages
        rd2 = rng.choice(len(M), 15, replace=False)
        r2 = B[M][rd2].mean(0); r2 = r2 / (np.linalg.norm(r2) + 1e-9)
        cos_rand.append(float(rnd @ r2))
    print(f'[B] 未见基因({len(cos_real)}): cos(real-kNN检索, 随机15基因均值Δ) = {np.mean(cos_real):.3f}', flush=True)
    print(f'    对照: cos(随机15基因均值Δ, 另一个随机15基因均值Δ) = {np.mean(cos_rand):.3f}', flush=True)

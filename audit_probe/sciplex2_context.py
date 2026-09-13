"""外部验证: SciPlex2 药物 × 数据内在细胞状态（louvain）× 对照 GC 上的配对设计

关键混淆: louvain 若在全部细胞（含处理）上计算，部分簇可能是**药物诱导**的 →
          必须检验"仅在 vehicle 细胞上重新聚类"是否给出相似的簇结构。
做法: 双轨 ——
  (a) 用原 louvain（可能有 drug 诱导成分）
  (b) 仅在 vehicle 细胞上重新聚类（纯对照态），再把处理细胞分配到最近的中心
判据: 两者结论一致才算稳健。
"""
import sys, os, warnings, numpy as np, pandas as pd, anndata
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from care import StateConditioner

A = anndata.read_h5ad('/workspace/data/SciPlex2_new.h5ad')
X = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
o = A.obs
drug = np.asarray(o['drug'].astype(str).values)
lv = np.asarray(o['louvain'].astype(str).values)
print(f'SciPlex2: {X.shape}  药物 {sorted(set(drug))}')

def build_states(labels, tag, min_cells=20):
    """按状态×药物算伪 bulk 与 Δ（相对该状态内的 Vehicle）"""
    C, D, keys = [], [], []
    for s in sorted(set(labels)):
        mv = (labels == s) & (drug == 'Vehicle')
        if mv.sum() < min_cells: continue
        ctrl = X[mv].mean(0)
        for d in sorted(set(drug) - {'Vehicle'}):
            md = (labels == s) & (drug == d)
            if md.sum() < min_cells: continue
            keys.append((s, d, int(mv.sum()), int(md.sum())))
            C.append(ctrl); D.append(X[md].mean(0) - ctrl)
    return np.stack(C), np.stack(D), keys

# ── (a) 原 louvain ──
Ca, Da, ka = build_states(lv, 'orig')
# ── (b) 仅在 vehicle 上重新聚类 ──
mv = drug == 'Vehicle'
Xv = X[mv]
sc0 = StandardScaler().fit(Xv)
pca0 = PCA(n_components=30, random_state=0).fit(sc0.transform(Xv))
Zv = pca0.transform(sc0.transform(Xv))
km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(Zv)
lab2 = np.empty(len(X), dtype=object)
lab2[mv] = [f'v{c}' for c in km.labels_]
lab2[~mv] = [f'v{c}' for c in km.predict(pca0.transform(sc0.transform(X[~mv])))]
Cb, Db, kb = build_states(lab2, 'vehicle-clustered')

# 混淆检验: 原 louvain 的簇是否被药物主导
ct = pd.crosstab(pd.Series(lv), pd.Series(drug))
frac = (ct.div(ct.sum(1), axis=0).max(1))
print(f'\n=== 混淆检验: 原 louvain 各簇被单一药物主导的程度 ===')
print(f'  最大药物占比: 中位 {frac.median():.2f}, 最大 {frac.max():.2f}')
print(f'  → 若某簇 >0.8 由单一药物占据，则该"状态"很可能是药物诱导的')
print(f'  受药物主导(>0.8)的簇数: {int((frac>0.8).sum())}/{len(frac)}')

def loso(C, D, keys, tag):
    st = sorted(set(k[0] for k in keys))
    a_, b_ = [], []
    for s in st:
        idx_te = [i for i, k in enumerate(keys) if k[0] == s]
        idx_tr = [i for i, k in enumerate(keys) if k[0] != s]
        if not idx_te or not idx_tr: continue
        # 对每个药物分别预测（该药物在留出状态下的响应）
        for i in idx_te:
            d = keys[i][1]
            tr = [j for j in idx_tr if keys[j][1] == d]
            if len(tr) < 2: continue
            base = D[tr].mean(0)
            a_.append(pearsonr(base, D[i])[0])
            sc = StateConditioner(n_state=min(5, len(tr) - 1), rank=min(3, len(tr) - 1)).fit(C[tr], D[tr])
            b_.append(pearsonr(sc.predict(C[i], base=base), D[i])[0])
    a_, b_ = np.array(a_), np.array(b_)
    print(f'\n[{tag}] 留一状态 × 逐药物: n={len(a_)}')
    print(f'   global-mean  均值 corr {a_.mean():.4f}')
    print(f'   状态条件化   均值 corr {b_.mean():.4f}   增益 {(b_-a_).mean():+.4f}')
    if len(a_) > 5:
        print(f'   Mann-Whitney p = {mannwhitneyu(b_, a_).pvalue:.4f}')
    return a_.mean(), b_.mean()

print(f'\n=== (a) 原 louvain（含潜在药物诱导成分）===')
print(f'  可用 (状态,药物) 格: {len(ka)}; 状态数 {len(set(k[0] for k in ka))}')
ra = loso(Ca, Da, ka, 'orig-louvain')
print(f'\n=== (b) 仅在 vehicle 细胞上重新聚类（纯对照态）===')
print(f'  可用 (状态,药物) 格: {len(kb)}; 状态数 {len(set(k[0] for k in kb))}')
rb = loso(Cb, Db, kb, 'vehicle-clustered')
print(f'\n=== 双轨一致性 ===')
print(f'  原 louvain 增益 {(ra[1]-ra[0]):+.4f}; vehicle 聚类增益 {(rb[1]-rb[0]):+.4f}')
ok = (ra[1]-ra[0] > 0.01) and (rb[1]-rb[0] > 0.01)
print(f'  → {"✅ 两条轨道都为正 → 外部验证通过" if ok else "⚠️ 不一致，需谨慎报告"}')
pd.DataFrame([dict(track='orig_louvain', base=ra[0], care=ra[1]),
              dict(track='vehicle_clustered', base=rb[0], care=rb[1])]).to_csv(
    'results/sciplex2_context.csv', index=False)

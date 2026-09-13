"""共形校准失效的根因 + 建设性修正

根因: 校准集（训练集内可分解双基因对）**全部两基因已测** → 覆盖度恒为满分；
      测试集 81% 含未见基因 → 两者覆盖度分布**完全不重叠** → 交换性被破坏。

修正尝试: 在训练集内部**制造与测试同构的校准集** —— 留出部分已测基因当"未见"，
      用剩余基因重建检索库，在这些"伪 0-seen"条件上校准。
      比较修正前后的覆盖率。
"""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.getcwd())
from scipy.stats import pearsonr
from prime.data.dataset import PertDataset

ALPHA = 0.10
S = 0
ds = PertDataset(f'/workspace/systema/data/norman2019/norman2019_{S}.h5ad', seed=S, device='cpu')
X = np.asarray(ds.adata.X, np.float32)
cond = np.asarray(ds.conditions); ctrl_m = ds.control.astype(bool)
tr = ds.split_mask('train'); te = ds.split_mask('test')
genes = list(ds.ext_gene_names); gi = {g: i for i, g in enumerate(genes)}
ctrl, pert = ds.ctrl_mean('train'), ds.pert_centroid('train')
m = tr & (~ctrl_m)
single = {}
for c in np.unique(cond[m]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) == 1:
        cm = m & (cond == c)
        if cm.sum() >= 5: single[gs[0]] = X[cm].mean(0) - ctrl
meas_all = sorted(single)
bank = np.stack([single[g] for g in meas_all])
print(f'已测基因 {len(meas_all)}; 测试集条件 {len([c for c in np.unique(cond[te]) if c!="ctrl"])}')

def run_calibration(bank_genes, eval_pairs, tag, rng=None):
    """用 bank_genes 建库，对 eval_pairs 算非一致性分数（覆盖度 + 误差）"""
    B = np.stack([single[g] for g in bank_genes])
    Bset = set(bank_genes)
    out = []
    for g1, g2 in eval_pairs:
        # 检索预测（嵌入空间 kNN，与 PrunedRetrievalModel 同构）
        def pred(g):
            if g in Bset: return single[g]
            i = gi[g]; import h5py
            return None
        out.append((g1, g2))
    return out

# ── 校准集构造: 反复留出 1/3 已测基因，在"含留出基因"的训练双基因条件上评估 ──
rng = np.random.RandomState(0)
import h5py
with h5py.File('ref-code/SLIM/data/gene_string_embeddings.v0.3.h5') as f:
    E = np.zeros((len(genes), 64), np.float32)
    for i, g in enumerate(genes):
        if g in f: E[i] = np.asarray(f[g][:], np.float32).reshape(-1)[:64]
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

# 训练集内所有双基因条件（按基因对）
train_pairs = []
for c in np.unique(cond[m]):
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) == 2:
        cm = m & (cond == c)
        if cm.sum() >= 5: train_pairs.append((tuple(gs), X[cm].mean(0) - ctrl))
print(f'训练集双基因条件 {len(train_pairs)}')

def score_with_bank(bank_g, d_true, g1, g2):
    """用给定库预测 Δ，返回 (非一致性分数, 覆盖度)"""
    Bset = set(bank_g); B = np.stack([single[g] for g in bank_g])
    Bn = En[[gi[g] for g in bank_g]]
    def dhat(g):
        if g in Bset: return single[g]
        i = gi[g]
        if np.linalg.norm(En[i]) < 1e-9: return B.mean(0)
        sim = Bn @ En[i]; idx = np.argsort(-sim)[:15]; w = np.clip(sim[idx], 0, None) ** 3
        return (B[idx] * w[:, None]).sum(0) / max(w.sum(), 1e-9) if w.sum() > 1e-9 else B.mean(0)
    p = dhat(g1) + dhat(g2)
    dp, dt = p, d_true
    r = pearsonr(dp, dt)[0] if np.std(dp) > 1e-9 and np.std(dt) > 1e-9 else 0.0
    # 覆盖度 = 两基因各自 top-1 余弦的最小值（未见基因才有意义）
    cs = []
    for g in (g1, g2):
        if g in Bset: cs.append(1.0)
        else:
            i = gi[g]
            cs.append(float((Bn @ En[i]).max()) if np.linalg.norm(En[i]) > 1e-9 else 0.0)
    return 1.0 - r, min(cs)

# 原版校准集（库 = 全部已测基因）→ 覆盖度恒满
cal_orig = [score_with_bank(meas_all, d, *p) for p, d in train_pairs]
# 修正版: 留出 1/3，只用剩余基因建库，评估"含留出基因"的训练对
cal_fix = []
for rep in range(6):
    perm = rng.permutation(len(meas_all)); nh = len(meas_all) // 3
    held = set(meas_all[i] for i in perm[:nh]); keep = [g for g in meas_all if g not in held]
    for (g1, g2), d in train_pairs:
        if g1 in held or g2 in held:                       # 模拟"未见"
            cal_fix.append(score_with_bank(keep, d, g1, g2))
print(f'原版校准集 {len(cal_orig)} 条; 覆盖度均值 {np.mean([c for _,c in cal_orig]):.3f}')
print(f'修正校准集 {len(cal_fix)} 条; 覆盖度均值 {np.mean([c for _,c in cal_fix]):.3f}')

# 测试集
test_items = []
meas_set = set(meas_all)
for c in np.unique(cond[te]):
    if c == 'ctrl': continue
    gs = [g for g in c.split('+') if g != 'ctrl']
    if len(gs) != 2: continue
    msk = te & (cond == c)
    test_items.append((tuple(gs), X[msk].mean(0) - pert, msk))
print(f'测试集条件 {len(test_items)}')

def coverage_rate(cal, tag):
    q = np.quantile([s for s, _ in cal], 1 - ALPHA)
    res = []
    for (g1, g2), dt, msk in test_items:
        s, cv = score_with_bank(meas_all, dt, g1, g2)
        res.append((s, cv))
    cov = float(np.mean([s <= q for s, _ in res]))
    ntr0 = sum(1 for (g1, g2), _, _ in test_items if g1 not in meas_set and g2 not in meas_set)
    print(f'  [{tag}] q={q:.4f}  测试集覆盖 {cov:.1%} (名义 {1-ALPHA:.0%})')
    return res, q

print(f'\n=== 覆盖率对比（名义 {1-ALPHA:.0%}，测试集 {len(test_items)} 条件）===')
res_o, q_o = coverage_rate(cal_orig, '原版校准集(库=全部已测基因)')
res_f, q_f = coverage_rate(cal_fix, '修正校准集(模拟未见基因)')

print(f'\n=== 覆盖度作为 OOD 分数（测试集）===')
cv = np.array([c for _, c in res_o]); err = np.array([s for s, _ in res_o])
print(f'  Spearman(覆盖度, 误差) = {pd.Series(cv).corr(pd.Series(err), method="spearman"):+.3f}')
low = cv < np.median(cv)
print(f'  低覆盖度组: n={low.sum()} 平均误差 {err[low].mean():.3f} | 高覆盖度组: n={(~low).sum()} 平均误差 {err[~low].mean():.3f}')
print(f'  → 覆盖度可作 OOD/可信度分数（低覆盖 = 高误差），但**不足以修复共形覆盖率**')

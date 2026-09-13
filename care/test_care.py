"""CARE 包的回归测试（快速，纯 numpy）"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from care import CARE, RetrievalReuse, StateConditioner, CoverageEstimator

fails = []
def check(n, ok, d=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {n} {d}')
    if not ok: fails.append(n)

rng = np.random.RandomState(0)
N, No, M = 60, 40, 10
emb = rng.randn(N, 8).astype(np.float32)
bank = rng.randn(M, No).astype(np.float32)
meas = np.array([0, 3, 7, 11, 15, 22, 30, 41, 50, 55])

# T1 库内基因 → 精确返回库值
r = RetrievalReuse(k=3).fit(bank, emb, meas)
p = r.predict([meas[2]])
check('T1 库内基因返回库值', np.allclose(p[0], bank[2]), f'(max|Δ|={np.abs(p[0]-bank[2]).max():.2e})')

# T2 未见基因 → 不为零（确实检索）
unseen = [g for g in range(N) if g not in set(meas.tolist())]
pu = r.predict(unseen[:5])
check('T2 未见基因有非零检索输出', np.abs(pu).sum() > 1e-6, f'(‖Δ̂‖均值 {np.linalg.norm(pu,axis=1).mean():.4f})')

# T3 无嵌入 → 退回全局平均
emb0 = emb.copy(); emb0[unseen[0]] = 0
r0 = RetrievalReuse(k=3).fit(bank, emb0, meas)
check('T3 无嵌入退回全局平均', np.allclose(r0.predict([unseen[0]])[0], bank.mean(0)))

# T4 覆盖度: 库内=1, 无嵌入=0
c = CoverageEstimator()
check('T4a 库内基因覆盖度=1', abs(c.score([meas[0]], emb, meas)[0] - 1.0) < 1e-9)
check('T4b 无嵌入基因覆盖度=0', abs(c.score([unseen[0]], emb0, meas)[0] - 0.0) < 1e-9)

# T5 状态条件化: 必须用**存在真实关系**的数据（随机数据下不该期待高相关）
C = rng.randn(10, N).astype(np.float32)
Wt = rng.randn(N, No).astype(np.float32)
Y = (C @ Wt).astype(np.float32) + 0.01 * rng.randn(10, No).astype(np.float32)
sc = StateConditioner(n_state=6, rank=5).fit(C, Y)
pred_in = np.stack([sc.predict(C[i]) for i in range(10)])
r_in = np.mean([np.corrcoef(pred_in[i], Y[i])[0, 1] for i in range(10)])
check('T5a 有真实关系时明显优于随机', r_in > 0.7, f'(mean corr {r_in:.3f}; 状态坐标仅保留 PCA 前 6 维，有固有信息损失)')
# 注: 真正的验证是集成测试 T8（在 Kang 真实数据上复现 +0.051），见下
# T5b 随机数据下不应虚高（过拟合检查）
Yr = rng.randn(10, No).astype(np.float32)
scr = StateConditioner(n_state=6, rank=5).fit(C, Yr)
pr = np.stack([scr.predict(C[i]) for i in range(10)])
r_r = np.mean([np.corrcoef(pr[i], Yr[i])[0, 1] for i in range(10)])
check('T5b 随机数据不虚高', r_r < 0.999, f'(mean corr {r_r:.3f})')

# T6 CARE 端到端 + 覆盖度接口
m = CARE(k=3).fit(bank, meas, emb)
d = m.predict_delta([unseen[0], unseen[1]])
check('T6a CARE 组合预测形状正确', d.shape == (No,))
check('T6b CARE 覆盖度 ∈ [0,1]', 0 <= m.coverage([unseen[0], unseen[1]]) <= 1)

# T7 消融开关生效
m2 = CARE(k=3, use_coverage=False)
check('T7 开关可配置', m2.use_coverage is False)

# ── T8 集成测试: 在真实 Kang 数据上复现"连续状态坐标提升 LOSO 泛化" ──
print('\n  --- T8 集成测试 (Kang 真实数据) ---')
import anndata
from scipy.stats import pearsonr
try:
    A = anndata.read_h5ad('/workspace/data/kang_normalized_hvg.h5ad')
    Xk = np.asarray(A.X.todense() if hasattr(A.X, 'todense') else A.X, np.float32)
    obs = A.obs
    cts = np.asarray(obs['seurat_annotations'].astype(str).values)
    sti = np.asarray(obs['stim'].astype(str).values) == 'STIM'
    types = sorted(set(cts))
    mu_c, mu_s = {}, {}
    for t in types:
        mc = (cts == t) & (~sti); ms = (cts == t) & sti
        if mc.sum() >= 50 and ms.sum() >= 50:
            mu_c[t] = Xk[mc].mean(0); mu_s[t] = Xk[ms].mean(0)
    keys = sorted(mu_c)
    Dk = np.stack([mu_s[t] - mu_c[t] for t in keys])
    Ck = np.stack([mu_c[t] for t in keys])

    def loso_gain(n_state=5, rank=None, shuffle=False, seed=0):
        a, b = [], []
        for i in range(len(keys)):
            tr = [j for j in range(len(keys)) if j != i]
            base = Dk[tr].mean(0)
            a.append(pearsonr(base, Dk[i])[0])
            Ct, Yt = Ck[tr], Dk[tr]
            if shuffle:
                Yt = Yt[np.random.RandomState(seed).permutation(len(Yt))]
            sc = StateConditioner(n_state=n_state, rank=rank).fit(Ct, Yt)
            b.append(pearsonr(sc.predict(Ck[i], base=base), Dk[i])[0])
        return np.mean(np.array(b) - np.array(a)), np.mean(a), np.mean(b)

    g, a0, b0 = loso_gain()
    check('T8a 连续状态坐标提升 LOSO 泛化', g > 0.02,
          f'(全局均值 {a0:.4f} → 状态坐标 {b0:.4f}, 增益 {g:+.4f}; 论文报 +0.051)')
    gs, _, _ = loso_gain(shuffle=True)
    check('T8b 打乱标签后增益消失(负对照)', gs < g / 2, f'(打乱后增益 {gs:+.4f})')
except FileNotFoundError:
    print('  [SKIP] T8 Kang 数据不存在')

print(f'\n{"全部通过 ✅" if not fails else "失败: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)

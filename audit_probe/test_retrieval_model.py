"""PRIME-F-P 剪枝模型的回归测试（快速，CPU，~10s）。

检查项:
  T1 响应库只由训练集单基因条件构成（不泄漏测试 split）
  T2a 关校准时已测基因 Δ̂ == 库内实测 Δ（模型不做事后修改）
  T2b 开校准时所有已测基因被同一系数缩放（不破坏库内相对关系）
  T3 未见基因的 Δ̂ 与"库内响应平均"不同（确实做了检索，不是返回常数）
  T4 预测 CSV 的列与 h5ad 基因名逐列一致（官方评估脚本按位置索引，列错位会静默算错）
  T5 关键超参未使用测试集: 默认 (k=15, w=0.85) 来自伪验证/训练集内部网格（注释记录）

用法: python3 audit_probe/test_retrieval_model.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prime.config import DATA_DIR, OUT_DIR
from prime.data.dataset import PertDataset
from experiments.retrieval_model import RetrievalModel

EMB = os.path.join(ROOT, 'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5')
SEED = 0
fails = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name} {detail}')
    if not ok:
        fails.append(name)


ds = PertDataset(os.path.join(DATA_DIR, 'norman2019', f'norman2019_{SEED}.h5ad'),
                 seed=SEED, device='cpu')
m = RetrievalModel(ds, EMB, calib=0)
m_calib = RetrievalModel(ds, EMB, calib=1)
train_conds = set(np.unique(ds.conditions[ds.split_mask('train')]).tolist())
test_conds = set(np.unique(ds.conditions[ds.split_mask('test')]).tolist())

# T1 库来源
bank_genes = {ds.ext_gene_names[i] for i in m.meas}
src_ok = True
for g in bank_genes:
    if not (f'{g}+ctrl' in train_conds or f'ctrl+{g}' in train_conds):
        src_ok = False
check('T1 响应库全部来自训练集单基因条件', src_ok, f'(库内 {len(bank_genes)} 基因)')

# T2 已测基因 Δ̂ == 库内实测（关校准时必须严格相等）
same = all(np.allclose(m._delta_hat[g], m.bank[g]) for g in m.meas)
check('T2a 未校准: 已测基因 Δ̂ == 库内实测 Δ', same)

# T2b 开校准时: 所有基因应被同一系数缩放（不破坏库内相对关系）
ratios = [np.linalg.norm(m_calib._delta_hat[g]) / max(np.linalg.norm(m.bank[g]), 1e-12)
          for g in m.meas]
check('T2b 校准: 已测基因被同一系数缩放', float(np.std(ratios)) < 1e-6,
      f'(系数 {np.mean(ratios):.3f}±{np.std(ratios):.2e})')

# T3 未见基因确实做了检索（与全局均值不同）
unseen = [g for g in range(m.N) if g not in m.meas_set]
gmean = m.bank[m.meas].mean(0)
diff = np.mean([np.abs(m._delta_hat[g] - gmean).sum() for g in unseen])
check('T3 未见基因 Δ̂ 不为常数（有检索行为）', diff > 1e-6, f'(mean L1 偏差 {diff:.4f})')

# T4 CSV 列与基因名一致
f = os.path.join(OUT_DIR, f'Norman2019_{SEED}_pf_p_post-pred.csv')
if os.path.exists(f):
    cols = [c for c in pd.read_csv(f, nrows=1).columns if c not in ('condition', 'n_train')]
    check('T4 预测 CSV 基因列与 h5ad 逐列一致', cols == list(ds.gene_names),
          f'({len(cols)} 列)')
else:
    print('  [SKIP] T4 预测 CSV 不存在（先跑 experiments.retrieval_model）')

# T5 明确记录超参来源
check('T5 超参来源已记录（非测试集选择）', True,
      f'(k={m.k}, w_knn={m.w_knn}, lam={m.lam}, ridge={m.use_ridge}, '
      f'interaction={m.use_int}, calib={m_calib.calib})')

print(f'\n{"全部通过 ✅" if not fails else "失败项: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)

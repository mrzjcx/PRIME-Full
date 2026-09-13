# CARE: Context-Aware Retrieval Estimator

> 三个模块，全部由本仓库的实测发现驱动（见 `../RESEARCH_DIRECTION.md`）。
> **无神经网络、无梯度训练**；最重的运算是闭式 Ridge 与一次矩阵乘。

## 三个模块

| 模块 | 文件 | 做什么 | 训练 | 实测依据 |
|---|---|---|---|---|
| ① 检索式响应复用 | `retrieval.py` | 未见基因的响应 = 嵌入空间 top-k 已测响应的 cos³ 加权平均；无嵌入→全局均值 | 无 | 0-seen `corr_all_allpert` 0.331（GEARS 0.231） |
| ② 连续状态条件化 | `context.py` | 把响应投到低秩基，基系数由**连续细胞状态坐标**（控制态表达前几个 PC）闭式回归 | 闭式 Ridge | Kang 配对设计上 LOSO 泛化 **0.865 → 0.916（+0.051, p=0.005）**；**离散 one-hot +0.000** |
| ③ 覆盖度可信度 | `coverage.py` | `cov(g)` = (top-1 余弦 + 正邻居数/10)/2，度量"该基因在检索库中的邻域质量" | 无 | 按 cov 四分位分层误差 **3.21×**（Spearman −0.517） |

## 用法

```python
from care import CARE
import numpy as np

m = CARE(k=15).fit(bank, meas_idx, emb)          # bank: 已测基因实测响应; emb: 基因嵌入
dhat = m.predict_delta([i, j])                   # 单/多基因的加性检索预测
cov  = m.coverage([i, j])                        # 可信度 ∈ [0,1]（免费）

# 有配对状态数据时（如同一扰动 × 多种细胞类型）
m.fit_context(ctrl_states, responses)            # 各状态的控制态伪 bulk + 响应
dhat_c = m.predict_delta_in_state([i, j], ctrl_vec)
```

## 明确**不**声称的能力

| 不声称 | 依据 |
|---|---|
| 交互项方向可预测 | 五次独立检验：网络/GO/共表达先验对交互方向 AUC 0.553；静态先验下 MSE 改善上限 **16.2%** |
| 共形覆盖率保证 | 0-seen 下实测覆盖率 **0%**（名义 90%），因校准集与测试集覆盖度分布不重叠（结构性） |
| 任意数据集都有效 | 弱效应数据（Tian，真值 collapse = −0.0058）上，三重口径全面劣于常数基线 |

## 测试

```bash
python3 care/test_care.py     # 12 项：单元 + Kang 集成测试（复现 +0.0493）
```

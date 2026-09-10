# PRIME-F (PF)

**PPI-Augmented Response Inference via Masked-Perturbation Embeddings — Full**
组合基因扰动转录响应预测的独立模型（完全脱离 GEARS 代码框架）。

## 核心创新（继承自 PRIME-base）
1. **PPI 增强基因嵌入**：共表达 GNN + STRING PPI GNN 双通道，可学习 λ_ppi 融合
2. **掩码 α 注意力**：top-K 响应基因上的基因-扰动选择性门控（仅对训练有单基因数据的扰动生效）
3. **统一扰动融合**：单/双基因统一融合路径
4. **纯 MSE 训练**：无一致性损失

## 相对 GEARS 的独立化改造
| 模块 | GEARS 原实现 | PRIME-F 实现 |
|---|---|---|
| 数据管线 | `PertData`/`DataSplitter` | `prime/data/`（自研，split 协议与基准一致） |
| GO 图 | gene2go Jaccard kNN 图 | `prime/graph/` 二部基因-GO term 图（go-basic.obo + goa_human.gaf.gz，可开关 λ_go） |
| 扰动编码 | 可学习扰动字典 + GO GNN | 扰动嵌入 = 先验条件化基因嵌入的投影 `d_g = proj(h_g)` |
| 组合融合 | sum + MLP 广播 | 交互感知融合 `Fuse([Σd; d1⊙d2; |d1−d2|])` |
| 解码器 | cross-gene 参数矩阵 | FiLM 风格条件解码 `Δ = MLP([h_g; c; h_g⊙c])`，残差输出 |

## 目录结构
```
prime/          # 独立代码包
  data/         #   数据加载、simulation split、top-K 响应统计
  graph/        #   PPI / 共表达 / GO 二部图构建
  model/        #   PRIME-F 模型
  train.py      #   训练 + 预测 + 内联评估
scripts/        # split 一致性校验等
eval/           # Systema 协议评估（对齐 /workspace/systema/src/run_systema_eval.py）
ref-papers/     # 基线方法论文
ref-code/       # 基线方法代码
```

## 快速开始
```bash
pip install -r requirements.txt
# 训练 Norman2019 seed 0
python -m prime.train --dataset norman2019 --seed 0 --method prime_f --device cuda:0
# 统一 Systema 评估（与历史基线同协议）
python /workspace/systema/src/run_systema_eval.py \
  --results_dir results --data_dir /workspace/systema/data/norman2019 \
  --dataset Norman2019 --methods prime_f prime gears cpa scgpt_ft nonctl-mean matching-mean \
  --seeds 0 1 2 --outfile results/systema_eval_prime_f.csv
```

## 数据集（外部只读引用）
- `norman2019`: /workspace/systema/data/norman2019/norman2019_{seed}.h5ad
- `adamson2016`: /workspace/systema/data/adamson2016/adamson2016_{seed}.h5ad
- `reploglek562`: /workspace/systema/data/replogle_k562/reploglek562_0.h5ad
- 先验: /workspace/data/prior_knowledge/（STRING PPI v12、go-basic.obo、goa_human.gaf.gz）

## 工作流
见 `work-flow.md`。

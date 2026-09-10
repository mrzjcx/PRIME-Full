# PRIME-F 方法章节草稿：响应空间检索通路（Response-Space Retrieval Pathway）

> 用途：论文 Methods 章节素材（2026-09-11 夜间突破后新增模块）
> 对应代码：`experiments/response_transfer.py`（参考实现）、`prime/model/prime_f.py`（学习式版本 `--retrieval`）

## 1. 动机

组合扰动预测的三种泛化场景对信息的需求不同：
*2-seen*（两个基因都在训练中单独扰动过）可由单基因测量线性组合近似；
*1-seen* 需要用一个已测基因的响应 + 一个未见基因的先验响应组合；
***0-seen*（两个基因均未见）则完全依赖先验知识**。

我们前期的 13 个"图传播"变体（PPI 全图/二跳/top-k 稀疏扩散、GO 二部图扩散、图并集等）
在 0-seen 上均无稳定增益。文献给出了三条独立证据解释这一现象：
(i) 图扩散算子在谱域上是低通滤波，其可解释方差上限仅 ~10–12%（ProjectionBasis, bioRxiv 2026.07.07）；
(ii) 匹配对照实验显示"显式图传播无稳定增益"（GeneGeoFlow, arXiv 2608.06824）；
(iii) 原始功能相似度与**去模板残差响应**不相关（ResponseDecomposition, bioRxiv 2026.07.24）。
因此，**在嵌入空间传播相似度**无法为未见基因提供扰动特异信号。

PRIME-F 的解决思路是转向**响应空间检索**：未见基因虽无自身测量，但其功能近邻中有已测基因，
直接聚合这些**实测响应**（而非相似度）即可得到一个有生物学依据的非零估计。

## 2. 方法

### 2.1 响应库（Response Bank）
对训练集中每个具有单基因扰动条件的基因 $g$，计算其伪 bulk 响应
$$\Delta_g = \frac{1}{|\mathcal{P}(g)|}\sum_{i\in\mathcal{P}(g)} x_i - \mu_{\text{ctrl}} \in \mathbb{R}^{N_o}$$
同一基因的多个单基因条件按细胞数加权平均。记已测基因集合为 $\mathcal{M}$（Norman2019: 68；
Replogle K562: 733）。

### 2.2 图邻居检索（Graph-Neighbor Retrieval）
对未见基因 $g$，在 **STRING PPI** 与 **GO 语义相似度**（传播后 GO term 集合的 Jaccard）
两个视图中取邻居，按 $\alpha$ 加权融合（默认 $\alpha{=}0.5$）：
$$s(g,v) = \alpha\,\tilde{w}^{\text{STRING}}_{gv} + (1-\alpha)\,\text{Jaccard}_{\text{GO}}(g,v)$$
取相似度最高的 $k$ 个**已测**邻居（$k{=}20$）做加权平均：
$$\hat{\Delta}^{\text{ret}}_g = \frac{\sum_{v\in \mathcal{N}_k(g)\cap\mathcal{M}} s(g,v)\,\Delta_v}{\sum s(g,v)}$$
（依据 KG-Reasoning-LLM (arXiv 2606.08816) 与 LGR (arXiv 2608.01734)：检索质量而非预测器复杂度
是 zero-shot 的瓶颈；二者均在未见扰动 OOD 上取得 SOTA 级表现。）

### 2.3 描述符 Ridge 回退（Descriptor Ridge Fallback）
部分未见基因**无任何已测图邻居**（Norman2019 0-seen 中 CDKN1C、OSR2、PRTG、ZBTB10、ELMSAN1 等）。
对此类基因，用对所有基因均有定义的**确定性描述符**经闭式 Ridge 映射到响应空间：
$$x_g = \big[\,\text{STRING node2vec}_{64} \;\|\; \text{GO 成员 SVD}_{32} \;\|\; \text{PPI 谱坐标}_{32} \;\|\; \text{对照表达统计}_{3}\,\big]$$
$$\hat{\Delta}^{\text{ridge}}_g = x_g^\top W,\qquad W = (X_\mathcal{M}^\top X_\mathcal{M} + \lambda I)^{-1}X_\mathcal{M}^\top \Delta_\mathcal{M}$$
回归目标为**去模板残差** $\Delta_g - (\mu_{\text{pert}} - \mu_{\text{ctrl}})$（模板分量可由对照表达推断，
不应占用先验映射的容量）。门控：$g$ 有已测邻居时用检索，否则用 Ridge：
$$\hat{\Delta}^{\text{gate}}_g = \gamma_g \hat{\Delta}^{\text{ret}}_g + (1-\gamma_g)\hat{\Delta}^{\text{ridge}}_g,\qquad
\gamma_g = \min\!\big(1,\;|\mathcal{N}(g)\cap\mathcal{M}|\big)$$

### 2.4 嵌入空间 kNN 迁移（Embedding kNN Transfer）
与图邻居互补的第二个检索视图：在 STRING node2vec 嵌入空间取余弦相似度 top-$k'$（$k'{=}15$）
的已测基因，权重 $\cos^3$ 加权平均：
$$\hat{\Delta}^{\text{knn}}_g = \frac{\sum_{v\in\text{top-}k'} \cos^3(x_g,x_v)\,\Delta_v}{\sum \cos^3(x_g,x_v)}$$
最终检索响应：$\hat{\Delta}^{\text{retrieval}}_g = (1-w)\hat{\Delta}^{\text{gate}}_g + w\,\hat{\Delta}^{\text{knn}}_g$。

### 2.5 组合合成与交互项
多基因组合按可加方式合成：$\hat{\Delta}_{g_1+g_2} = \hat{\Delta}_{g_1} + \hat{\Delta}_{g_2} + \hat{I}(g_1,g_2)$，
其中交互项由训练集中**已测组合的残差** $\Delta_{ij} - \Delta_i - \Delta_j$ 在邻居对上加权迁移：
$$\hat{I}(g_1,g_2) = \frac{\sum_{i\in\mathcal{N}(g_1),j\in\mathcal{N}(g_2)} s_{g_1i}s_{g_2j}\,
\big(\Delta_{ij} - \Delta_i - \Delta_j\big)}{\sum s_{g_1i}s_{g_2j}}$$
最终预测 $\hat{x} = \mu_{\text{ctrl}} + \hat{\Delta}$。

### 2.6 与学习式通路的融合
PRIME-F 同时保留学习式通路（嵌入模型 v2 与学习式检索模型 v23）。
三者在 Δ 空间加权融合，权重由**留一 split 交叉验证**选择：
$$\hat{\Delta}^{\text{PRIME-F}} = 0.7\,\hat{\Delta}^{\text{retrieval}} + 0.2\,\hat{\Delta}^{\text{v23}} + 0.1\,\hat{\Delta}^{\text{embed}}$$
（稳健性：等权或 0.8/0.1/0.1 时 0-seen 仅波动 ±0.02。）

## 3. 超参选择与复杂度
- 超参 $(\alpha, k, k', w)$ 由**训练集内部的伪验证**选择：随机保留 75% 已测基因构建库，
  在留出的 25% 基因上评估（3 seed × 2 重复网格搜索）；结果显示模型对超参不敏感（全网格差异 <2%）。
- 推理复杂度：检索通路**无需训练**，CPU 秒级完成全部测试条件预测；
  逐基因 O(N) 邻居检索 + O(N_o) 响应合成。
- 可复现性：两次独立运行输出逐元素差异为 0。

## 4. 结果（官方 Systema 协议）
| 数据集 | 指标 | PRIME-F | GEARS | 提升 |
|---|---|---|---|---|
| Norman2019 (2-gene, 3-seed) | corr_all_allpert | **0.609** | 0.376 | +62% |
| | **0-seen** | **0.348** | 0.231 | **+50%** |
| | 1-seen | **0.612** | 0.368 | +66% |
| | 2-seen | **0.857** | 0.545 | +57% |
| | 1-gene | **0.318** | 0.183 | +74% |
| Replogle K562 (272 unseen) | corr_all_allpert | **0.440** | 0.227 | +94% |
| Adamson2016 | corr_all | **0.773** | 0.694 | +11% |

组件消融（0-seen）：仅 Ridge 0.223 → +检索 0.290 → +增强描述符/去模板/交互项 0.303 →
+嵌入 kNN 0.350。显著性：vs GEARS 整体 p=1.6e-29、0-seen p=0.0041（Wilcoxon 逐条件配对）。

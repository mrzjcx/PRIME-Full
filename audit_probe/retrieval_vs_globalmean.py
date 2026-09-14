"""检索 vs 全局平均兜底 vs 随机邻居（CARE_COMPARISON.md §5.1 的关键实验）。

结论（Norman2019 seed0，41 个未见单基因测试条件）:
  真实邻居检索 corr=0.5391 | 随机邻居 0.4462 | 全局平均兜底 0.5485
  检索 vs 随机: p=5.3e-07 ***（嵌入邻居确有信息）
  检索 vs 兜底: p=0.71  n.s.（检索的"个体化方向"几乎不含超出共同响应程序的信息）
"""
import sys, numpy as np, warnings; warnings.filterwarnings('ignore'); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.stats import pearsonr, wilcoxon
from prime.data.dataset import PertDataset
from experiments.pruned_model import PrunedRetrievalModel
ds=PertDataset('/workspace/systema/data/norman2019/norman2019_0.h5ad',seed=0,device='cpu')
m=PrunedRetrievalModel(ds,'ref-code/SLIM/data/gene_string_embeddings.v0.3.h5',k=15,calib=False)
te=ds.split_mask('test'); ctrl=ds.ctrl_mean('train'); rng=np.random.default_rng(0)
gmean=m.bank[m.meas].mean(0)
def pc(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return 0.0 if np.std(a)<1e-10 or np.std(b)<1e-10 else float(pearsonr(a,b)[0])
singles=[c for c in np.unique(ds.conditions[te]) if c!='ctrl' and len([x for x in c.split('+') if x!='ctrl'])==1]
G=[];GT=[]
for c in singles:
    g=ds.gene2idx[[x for x in c.split('+') if x!='ctrl'][0]]
    if g in m.meas_set: continue
    G.append(g); GT.append(ds.adata.X[te&(ds.conditions==c)].mean(0)-ctrl)
def knn(g, random=False):
    if np.linalg.norm(m.Xn[g])<1e-9: return gmean
    sim=m.Xn[m.meas]@m.Xn[g]
    tp=rng.choice(len(m.meas),15,replace=False) if random else np.argsort(-sim)[:15]
    w=np.clip(sim[tp],0,None)**3
    if w.sum()<=1e-9: return gmean
    return (m.bank[m.meas[tp]]*w[:,None]).sum(0)/w.sum()
c_real=[];c_rand=[];c_gm=[]
for g,gt in zip(G,GT):
    c_real.append(pc(knn(g),gt)); c_gm.append(pc(gmean,gt))
    c_rand.append(np.mean([pc(knn(g,random=True),gt) for _ in range(20)]))
c_real,c_rand,c_gm=map(np.array,(c_real,c_rand,c_gm))
print(f'未见单基因 n={len(G)}')
print(f'  真实邻居检索 corr = {c_real.mean():.4f}')
print(f'  随机邻居检索 corr = {c_rand.mean():.4f}   (20 次平均)')
print(f'  全局平均兜底 corr = {c_gm.mean():.4f}')
print(f'  检索 vs 随机: Δ={c_real.mean()-c_rand.mean():+.4f}, Wilcoxon p={wilcoxon(c_real,c_rand).pvalue:.3g}')
print(f'  检索 vs 兜底: Δ={c_real.mean()-c_gm.mean():+.4f}, Wilcoxon p={wilcoxon(c_real,c_gm).pvalue:.3g}')
# 用 L2 也看一遍
print(f'\n  L2: 真实 {np.mean([np.linalg.norm(knn(g)-gt) for g,gt in zip(G,GT)]):.4f} '
      f'随机 {np.mean([np.linalg.norm(knn(g,random=True)-gt) for g,gt in zip(G,GT)]):.4f} '
      f'兜底 {np.mean([np.linalg.norm(gmean-gt) for gt in GT]):.4f}')

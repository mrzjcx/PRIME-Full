"""审计 6: Replogle K562 —— 检索库基因与"未见"测试基因是否有交集？(协议自洽性)"""
import numpy as np, os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prime.data.dataset import PertDataset
from prime.config import DATA_DIR
p = f'{DATA_DIR}/replogle_k562/reploglek562_0.h5ad'
ds = PertDataset(p, seed=0, device='cpu')
print('cells', ds.adata.n_obs, 'n_genes(ext)', ds.n_genes, 'n_hvg', ds.n_hvg, 'extra', len(ds.extra_genes))
_, hs, delta = ds.single_gene_stats(k_sparse=100)
bank_genes = {ds.ext_gene_names[i] for i in np.where(hs)[0]}
tr = ds.split_mask('train'); te = ds.split_mask('test')
trc = set(np.unique(ds.conditions[tr]).tolist())
pert_genes_tr = {g for c in trc for g in c.split('+') if g != 'ctrl'}
pert_genes_te = {g for c in np.unique(ds.conditions[te]) for g in c.split('+') if g != 'ctrl'}
print(f'检索库基因 {len(bank_genes)} | 训练扰动基因 {len(pert_genes_tr)} | 测试扰动基因 {len(pert_genes_te)}')
print(f'库 ∩ 测试扰动基因 = {len(bank_genes & pert_genes_te)}  (应为 0: 测试基因不得已在库中)')
print(f'库 ∩ 训练扰动基因 = {len(bank_genes & pert_genes_tr)}')
print(f'测试条件中"基因已在库"的条件数 = '
      f'{sum(1 for c in np.unique(ds.conditions[te]) if any(g in bank_genes for g in c.split("+") if g != "ctrl"))}'
      f' / {len(np.unique(ds.conditions[te]))}')
# 单基因测试条件(该数据集主指标)
one = [c for c in np.unique(ds.conditions[te]) if len([g for g in c.split('+') if g != 'ctrl']) == 1]
print(f'测试单基因条件 {len(one)}；其中基因在库中的 = {sum(1 for c in one if [g for g in c.split("+") if g!="ctrl"][0] in bank_genes)}')

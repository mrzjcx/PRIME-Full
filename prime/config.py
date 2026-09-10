"""PRIME-F 全局路径与默认配置（相对路径，PROJECT_ROOT 自动推导）。"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── 数据（可由环境变量覆盖）──────────────────────────────────────────
# 各数据集目录需包含 {dataset}_{seed}.h5ad（含 split 标签，Systema 参考格式）
DATA_DIR = os.environ.get('PRIMEF_DATA',
                          '/workspace/systema/data')
PPI_LINKS = os.environ.get('PRIMEF_PPI_LINKS',
                           '/workspace/data/prior_knowledge/9606.protein.links.v12.0.txt.gz')
PPI_ALIASES = os.environ.get('PRIMEF_PPI_ALIASES',
                             '/workspace/data/prior_knowledge/9606.protein.aliases.v12.0.txt.gz')
GO_OBO = os.environ.get('PRIMEF_GO_OBO',
                        '/workspace/data/prior_knowledge/go-basic.obo')
GO_GAF = os.environ.get('PRIMEF_GO_GAF',
                        '/workspace/data/prior_knowledge/goa_human.gaf.gz')

# ── 输出目录 ────────────────────────────────────────────────────────
OUT_DIR = os.path.join(PROJECT_ROOT, 'results')
CKPT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
GRAPH_DIR = os.path.join(PROJECT_ROOT, 'graphs')   # 预构建图缓存
FIG_DIR = os.path.join(PROJECT_ROOT, 'figures')
for d in (OUT_DIR, CKPT_DIR, GRAPH_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)

# ── 默认超参（对齐原 PRIME-base 配方）───────────────────────────────
DEFAULTS = dict(
    hidden=64,
    epochs=15,
    lr=1e-3,
    batch=32,
    k_sparse=100,
    lambda_ppi=0.2,
    lambda_go=0.2,
    lambda_go_learnable=True,
    lambda_ppi_learnable=True,
    coexpr_weight=0.2,
    coexpr_threshold=0.4,
    coexpr_k=20,
    ppi_score_cutoff=400,
    num_coexpr_layers=1,
    num_ppi_layers=1,
    num_go_layers=2,
    seed=0,
    device='cuda:0',
)

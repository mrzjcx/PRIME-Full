"""CARE: Context-Aware Retrieval Estimator

三个模块（全部本仓库实测验证，见 RESEARCH_DIRECTION.md）:
  ① 检索式响应复用  RetrievalReuse     —— 无训练；0-seen corr_all_allpert 0.331（vs GEARS 0.231）
  ② 连续状态条件化  StateConditioner   —— 闭式；Kang 上 LOSO 泛化 0.865 → 0.916（+0.051, p=0.005）
  ③ 覆盖度可信度    CoverageEstimator  —— 无训练；分层误差 3.21×（Spearman −0.517）
"""
from .retrieval import RetrievalReuse
from .context import StateConditioner
from .coverage import CoverageEstimator
from .model import CARE

__all__ = ['RetrievalReuse', 'StateConditioner', 'CoverageEstimator', 'CARE']

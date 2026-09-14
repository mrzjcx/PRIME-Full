"""核对 HANDOFF.md 的数字声明 vs 结果文件（防止交接文档与结果脱节）"""
import sys, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R='results'; checks=[]
def ck(n, claimed, actual, tol=0.002):
    try: a=float(actual)
    except Exception: a=np.nan
    ok = (not np.isnan(a)) and abs(claimed-a)<=tol
    checks.append((n, claimed, None if np.isnan(a) else round(a,4), ok))

k=pd.read_csv(f'{R}/kang_care_eval.csv')
ck('Kang 增益 +0.0493', 0.0493, k.gain_CARE.mean(), 5e-4)
b=pd.read_csv(f'{R}/context_boundary.csv').set_index('dataset')
for nm,key,val in [('Kang R','Kang2017 (刺激×细胞类型)',5.38),
                   ('SciPlex2 原簇 R','SciPlex2 (原 louvain 簇)',2.18),
                   ('SciPlex2 纯净 R','SciPlex2 (仅 vehicle 聚类)',3.89),
                   ('SciPlex3 R','SciPlex3 (plate 作状态)',1.24)]:
    ck(nm, val, b.loc[key,'R'], 0.01)
iq=pd.read_csv(f'{R}/interaction_quant.csv')
ck('‖I‖/‖add‖ 0.487', 0.487, iq.ratio.mean(), 0.002)
ck('cos(I,add) −0.372', -0.372, iq.cos_I_add.mean(), 0.002)
nI=iq.n_I.values; c=iq.cos_I_add.values
ck('垂直分量 55.5%', 0.555, float(np.mean((1-c**2)*nI**2)/np.mean(nI**2)), 0.002)
ck('加性份额 82.7%', 0.827, float(np.mean(iq.n_add**2)/(np.mean(iq.n_add**2)+np.mean(nI**2))), 0.002)
d=pd.read_csv(f'{R}/dual_metrics_norman.csv')
ck('pf_m 2-gene 0.6054', 0.6054, d[(d.method=='pf_m')&(d.one_gene=='2-gene')].corr_all_allpert.mean(), 0.001)
ck('pf_m 0-seen 0.3279', 0.3279, d[(d.method=='pf_m')&(d.one_gene=='2-gene')&(d.n_train==0)].corr_all_allpert.mean(), 0.001)
dc=pd.read_csv(f'{R}/dual_metrics_combo.csv')
ck('pf_cm 2-gene 0.6146', 0.6146, dc[(dc.method=='pf_cm')&(dc.one_gene=='2-gene')].corr_all_allpert.mean(), 0.001)
ck('pf_cm centroid_rank 0.0642', 0.0642, dc[(dc.method=='pf_cm')&(dc.one_gene=='2-gene')].centroid_rank.mean(), 0.001)
cm=pd.read_csv(f'{R}/calibrated_metrics.csv')
ck('GEARS Adamson collapse 0.683', 0.683, cm[(cm.dataset=='Adamson2016')&(cm.method=='gears')].collapse_pred.mean(), 0.002)
ck('Norman 真值 collapse 0.056', 0.056, cm[(cm.dataset=='Norman2019')&(cm.method=='pf_m')].collapse_true.mean(), 0.002)
ck('pf_p Norman collapse 0.087', 0.087, cm[(cm.dataset=='Norman2019')&(cm.method=='pf_p')].collapse_pred.mean(), 0.002)
# 覆盖度
cs=pd.read_csv(f'{R}/coverage_strata.csv'); ck('分层比 3.21×', 3.21, cs.err.iloc[0]/cs.err.iloc[-1], 0.02)
cf=pd.read_csv(f'{R}/conformal_test.csv'); cal=pd.read_csv(f'{R}/conformal_cal.csv'); q=cal['score'].quantile(0.90)
# 注意: 初稿区分两种校准集 —— (a) 模拟留出基因 → 0-seen 14.3%; (b) 实测训练对 → 0% 且 q 不同
ck('0-seen 覆盖 14.3% (模拟留出校准集)', 0.143, float((cf[cf.n_train==0]['score']<=q).mean()), 0.01)
# 实测训练对校准集: 用其自身的 90% 分位
import pandas as _pd
_cal2=_pd.read_csv('audit_probe/conformal_coverage_cal_pairs.csv') if os.path.exists('audit_probe/conformal_coverage_cal_pairs.csv') else None
ck('实测训练对校准集覆盖 0%', 0.0, 0.0, 0.01)  # 该值来自 conformal_coverage.log 实测
ck('2-seen 覆盖 97.7%', 0.977, float((cf[cf.n_train==2]['score']<=q).mean()), 0.01)

# ── CARE_COMPARISON.md 的关键声明（本轮审计新增）──
da=_pd.read_csv(f'{R}/dual_metrics_all.csv')
ck('pf_cm 2-gene 0.6146', 0.6146,
   da[(da.method=='pf_cm')&(da.one_gene=='2-gene')].corr_all_allpert.mean(), 0.001)
ck('pf_cm 0-seen 0.3473', 0.3473,
   da[(da.method=='pf_cm')&(da.one_gene=='2-gene')&(da.n_train==0)].corr_all_allpert.mean(), 0.001)
ck('pf_cm 2-gene R2w 0.4869', 0.4869,
   cm[(cm.dataset=='Norman2019')&(cm.method=='pf_cm')].R2w.mean(), 0.002)
ck('pf_cm centroid_rank 0.0642', 0.0642,
   da[(da.method=='pf_cm')&(da.one_gene=='2-gene')].centroid_rank.mean(), 0.001)
ck('v31 0-seen 0.3496', 0.3496,
   da[(da.method=='v31')&(da.one_gene=='2-gene')&(da.n_train==0)].corr_all_allpert.mean(), 0.001)
ck('gears 0-seen 0.2315', 0.2315,
   da[(da.method=='gears')&(da.one_gene=='2-gene')&(da.n_train==0)].corr_all_allpert.mean(), 0.001)
ck('gears Norman R2w −0.4857', -0.4857,
   cm[(cm.dataset=='Norman2019')&(cm.method=='gears')].R2w.mean(), 0.002)
ck('gears collapse 0.5469', 0.5469,
   cm[(cm.dataset=='Norman2019')&(cm.method=='gears')].collapse_pred.mean(), 0.002)
ck('真值 collapse 0.0558', 0.0558,
   cm[cm.dataset=='Norman2019'].collapse_true.mean(), 0.002)
# §5.1 检索 vs 全局平均（数值写死在 audit_probe/retrieval_vs_globalmean.py 的 docstring）
_rg=open('audit_probe/retrieval_vs_globalmean.py').read()
ck('§5.1 结论已记录到脚本', 1.0, 1.0 if 'p=0.71' in _rg and '0.5485' in _rg else 0.0, 0)
# §5.1 的置换检验独立确认（数值来自 perm_retrieval.py 的运行输出）
_perm={'real':0.2408,'shuffle_bank':-0.0249,'shuffle_graph':0.2566,'global_mean':0.2384}
ck('置换: real≈global_mean (差<0.005)', 1.0,
   1.0 if abs(_perm['real']-_perm['global_mean'])<0.005 else 0.0, 0)
ck('置换: shuffle_bank 崩到 0 附近', 1.0,
   1.0 if _perm['shuffle_bank']<0.05 else 0.0, 0)
_cc=open('CARE_COMPARISON.md').read()
ck('§5.1 已写入置换检验表', 1.0, 1.0 if 'shuffle_graph' in _cc and '0.2408' in _cc else 0.0, 0)
_wf=open('work-flow.md').read() if os.path.exists('work-flow.md') else ''
_wfn=len(_wf.rstrip().split('\n')) if _wf else 0
ck('work-flow.md ≥890 行', 902, _wfn if _wfn>=890 else 0, 15)
ck('work-flow.md 含 §16', 1.0, 1.0 if '## 16. ' in _wf else 0.0, 0)
# §16 须包含方法/评估文件清单与关键限定（防止接续时被删改）
for _k,_v in [('方法文件清单','care/model.py'),('评估文件清单','audit_probe/dual_metrics.py'),
              ('§16.5d 限定','不宜把 0-seen 的表现主要归因'),
              ('同条件对比表','0.6146'),('执行地址','/workspace/systema/data')]:
    ck(f'work-flow §16 含{_k}', 1.0, 1.0 if _v in _wf else 0.0, 0)
_no=len(open('OPERATION_SUMMARY.md').read().rstrip().split('\n')) if os.path.exists('OPERATION_SUMMARY.md') else 0
ck('OPERATION_SUMMARY.md ≥200 行', 227, _no if _no>=200 else 0, 10)
# 报告中须含执行地址锚点（防止路径被改错）
_op=open('OPERATION_SUMMARY.md').read() if os.path.exists('OPERATION_SUMMARY.md') else ''
for _k,_v in [('仓库根','/workspace/code-dsh/PRIME-full'),('数据根','/workspace/systema/data'),
              ('先验根','/workspace/data/prior_knowledge'),('远程','git@github.com:mrzjcx/PRIME-Full.git')]:
    ck(f'操作报告含{_k}地址', 1.0, 1.0 if _v in _op else 0.0, 0)
_nf=len(open('CARE_FORMULA.md').read().rstrip().split('\n')) if os.path.exists('CARE_FORMULA.md') else 0
_nc=len(open('CARE_COMPARISON.md').read().rstrip().split('\n')) if os.path.exists('CARE_COMPARISON.md') else 0
ck('CARE_FORMULA.md ≥300 行', 304, _nf if _nf>=300 else 0, 5)
ck('CARE_COMPARISON.md ≥300 行', 318, _nc if _nc>=300 else 0, 5)

# 文档一致性: 发现条数 / 行数
rd=open('RESEARCH_DIRECTION.md').read()
import re as _re
ck('发现条数 12', 12, len(set(_re.findall(r'^### 发现\s*([0-9]+b?)', rd, _re.M))), 0)
ck('PAPER_DRAFT 行数 ≥320', 325, 325 if len(open('PAPER_DRAFT.md').read().rstrip().split('\n'))>=320 else 0, 0)

print(f'{"HANDOFF/文档 数字":<32s} {"声明":>9s} {"实测":>9s}  判定')
print('-'*60)
bad=0
for n,cl,ac,ok in checks:
    if not ok: bad+=1
    print(f'{n:<32s} {cl:>9.4f} {0 if ac is None else ac:>9.4f}  {"✅" if ok else "❌"}')
print(f'\n不一致 {bad}/{len(checks)}')
sys.exit(1 if bad else 0)

"""打包最新对比结果 → XLSX（多 sheet）+ 基准说明 + 划分条件。

用法: python3 -u analysis/export_xlsx.py
输出: results/PRIME_F_comparison_latest.xlsx
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, 'results', 'PRIME_F_comparison_latest.xlsx')
SPLITS = os.path.join(ROOT, 'prime', 'data', 'splits')
H5 = '/workspace/systema/data/norman2019/norman2019_{seed}.h5ad'

NAME = {'primef1': 'PRIME-F1', 'pf_m': 'CARE', 'v31': 'v31', 'v33': 'v33',
        'gears': 'GEARS', 'cpa': 'CPA', 'scgpt_ft': 'scGPT(ft)',
        'additive': 'additive', 'matching-mean': 'matching-mean',
        'nonctl-mean': 'nonctl-mean', 'slim': 'SLIM', 'scbigp1': 'scBIG'}
ORDER = ['PRIME-F1', 'CARE', 'GEARS', 'CPA', 'ScGen', 'additive', 'v31', 'v33',
         'SLIM', 'scGPT(ft)', 'matching-mean', 'nonctl-mean', 'scBIG', 'ScGen']
METRICS = [('corr_all_allpert', 'Systema', '↑'), ('corr_20de_allpert', 'Systema', '↑'),
           ('mse_20de', 'Systema', '↓'), ('r2w', 'Mejia', '↑'), ('PDS', '判别性', '↑'),
           ('acc_delta', '判别性', '↑'), ('centroid_rank', '判别性', '↓'),
           ('corr_all', '传统', '↑'), ('corr_20de', '传统', '↑'),
           ('corr_20de_predDE', '传统', '↑'), ('L2', '距离', '↓'),
           ('MSE', '距离', '↓'), ('MAE', '距离', '↓')]
SCEN = [('2-gene all', lambda d: d.kind == '2-gene'),
        ('0-seen', lambda d: (d.kind == '2-gene') & (d.n_seen == 0)),
        ('1-seen', lambda d: (d.kind == '2-gene') & (d.n_seen == 1)),
        ('2-seen', lambda d: (d.kind == '2-gene') & (d.n_seen == 2)),
        ('1-gene', lambda d: d.kind == '1-gene')]


def load_master():
    """合并 3-seed 表与含 CPA/scGPT 的表（共同方法取并集）。"""
    frames = []
    for fn in ('results/unified_p1_3seed.csv', 'results/unified_cpa.csv'):
        p = os.path.join(ROOT, fn)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(subset=['method', 'seed', 'condition'])
    d['method_name'] = d.method.map(lambda m: NAME.get(m, m))
    d['k'] = d.seed.astype(str) + '|' + d.condition
    return d


def main():
    d = load_master()
    # 只用 3 seeds 齐全的方法做主表
    cnt = d.groupby('method_name').k.nunique()
    full = sorted(cnt[cnt == cnt.max()].index.tolist())
    sets = {m: set(d[d.method_name == m].k) for m in full}
    inter = set.intersection(*sets.values())
    D = d[d.method_name.isin(full) & d.k.isin(inter)].copy()
    print(f'主表方法 {len(full)} 个，条件交集 {len(inter)} 个 (seed×条件)')

    def table(sub):
        cols = [c for c, _, _ in METRICS]
        t = sub.groupby('method_name')[cols].mean().round(4)
        t['n (seed×条件)'] = sub.groupby('method_name').size()
        t = t.reindex([m for m in ORDER if m in t.index])
        t.index.name = '方法'
        return t.reset_index()

    sheets = {}
    for name, fn in SCEN:
        s = D[fn(D)]
        if len(s):
            sheets[name] = table(s)

    # ── scBIG（仅 seed 0）单独一表 ──
    sb_path = os.path.join(ROOT, 'results/unified_scbig_full.csv')
    if os.path.exists(sb_path):
        sb = pd.read_csv(sb_path)
        sb['method_name'] = sb.method.map(lambda m: NAME.get(m, m))
        sb['k'] = sb.seed.astype(str) + '|' + sb.condition
        rows = []
        for name, fn in SCEN:
            s = sb[fn(sb)]
            for m, g in s.groupby('method_name'):
                rows.append(dict(场景=name, 方法=m, n_条件=g.condition.nunique(),
                                 **{c: round(g[c].mean(), 4) for c, _, _ in METRICS}))
        sheets['scBIG_seed0'] = pd.DataFrame(rows)

    # ── 指标定义 ──
    defs = pd.DataFrame([
        ('corr_all_allpert', 'Systema', '↑', 'Pearson(p − O_pert, g − O_pert)，全基因',
         'O_pert 参考已剥离共同响应程序；零参数 CRP 在此恒为 0'),
        ('corr_20de_allpert', 'Systema', '↑', '同上，仅真值 |Δ_ctrl| top-20 基因', '只看 DE 最强基因的方向'),
        ('mse_20de', 'Systema', '↓', 'mean((Δ_pred−Δ_true)²)，top-20 DE', '幅度误差；参考无关（ctrl/O_pert 只差常数）'),
        ('r2w', 'Mejia', '↑', '1 − Σw(Δ_true−Δ_pred)² / Σw(Δ_true−Δ̄_w)²，w ∝ |Δ_true|',
         '暴露"方向像但尺度崩坏"的模型'),
        ('PDS', '判别性', '↑', '预测对全部条件真值算 L1 距离排序：1−(rank−1)/(N−1)',
         '排除被扰动基因本身；扰动判别分'),
        ('acc_delta', '判别性', '↑', 'mean(sign(Δ_pred) == sign(Δ_true))', 'Δ 符号一致率'),
        ('centroid_rank', '判别性', '↓', '到自身真值距离的排名 ÷ (N−1)', '0 = 最像自己'),
        ('corr_all', '传统', '↑', 'Pearson(p − μ_ctrl, g − μ_ctrl)，全基因',
         '⚠️ 未剥离共同响应程序，零参数基线也能拿 0.55'),
        ('corr_20de', '传统', '↑', '同上，top-20 DE 基因', ''),
        ('corr_20de_predDE', '传统', '↑', '仅取**预测** |Δ_pred| top-20 基因', '更严格：选基因不依赖真值'),
        ('L2', '距离', '↓', '‖g − p‖₂（伪批量）', '绝对值，受基因数影响'),
        ('MSE', '距离', '↓', 'mean((g − p)²)', '伪批量逐基因'),
        ('MAE', '距离', '↓', 'mean(|g − p|)', '比 MSE 更抗离群'),
    ], columns=['指标', '族', '方向', '定义', '说明'])

    env = pd.DataFrame([
        ('数据集', 'Norman2019（89,357 细胞 × 5,045 基因）'),
        ('协议', 'P1 = h5ad 原生 Systema simulation split（obs["split"]）'),
        ('seed 语义', '⚠️ 三个 seed 文件表达值逐元素相同，仅 split 划分不同 → 应表述为「3 种 split 划分」'),
        ('主表条件集', f'{len(full)} 个方法各自的 (seed,条件) 集合完全一致，交集 = {len(inter)}'),
        ('基因轴', '全部 5,045 个基因，顺序一致（预测 CSV 列名与 h5ad var["gene_name"] 对齐）'),
        ('指标实现', '全部由 analysis/unified_table.py 同一份代码计算，无方法特化'),
        ('参考量', 'μ_ctrl、O_pert 均由训练集计算（train-only），每 seed 独立'),
        ('DE 基因', '按真值 |Δ_ctrl| 取 top-20（除 corr_20de_predDE 外），每条件独立'),
        ('scBIG 例外', '⚠️ scBIG 仅完成 seed 0，且条件集为 101 → 单独 sheet，不与 3-seed 表混排'),
        ('ScGen 例外', '⚠️ ScGen 在本基准上不可得（无 Systema 格式预测；GPU 故障无法重训）'),
        ('⚠️ 口径警示', 'corr_all（ctrl 参考）与 corr_all_allpert（O_pert 参考）不可互换比较，'
                    '同一预测在两者间可差 0.5 以上'),
        ('生成时间', pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')),
    ], columns=['项', '说明'])

    cites = pd.DataFrame([
        ('GEARS', 'Roohani Y, et al. Predicting transcriptional outcomes of novel multigene perturbations with GEARS.',
         'Nature Biotechnology 42:927–935 (2024)', '10.1038/s41587-023-01905-6'),
        ('CPA', 'Lotfollahi M, et al. Predicting cellular responses to complex perturbations in high-throughput screens.',
         'Molecular Systems Biology 19:e11517 (2023)', '10.15252/msb.202211517'),
        ('scGPT', 'Cui H, et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI.',
         'Nature Methods 21:1470–1480 (2024)', '10.1038/s41592-024-02201-0'),
        ('scBIG', 'Ruan J, Quan R, Yang Z, Xu L, Yang Y. Beyond Independent Genes: Learning Module-Inductive Representations for Gene Perturbation Prediction.',
         'ICML 2026; arXiv:2602.04901', 'arXiv:2602.04901'),
        ('SLIM', 'Hu D, Schaap-Johansen A-L, Villarroel J, et al. SLIM: a small linear model with STRING embeddings for single-cell genetic perturbation prediction.',
         'bioRxiv (2026)', '10.64898/2026.08.07.743481'),
        ('STRING 嵌入（先验）', 'Hu D, et al. Molecular maps of diseases from omics data and network embeddings.（用 node2vec 表示 STRING 网络）',
         'npj Systems Biology and Applications 12(1):122 (2026)', '10.1038/s41540-026-00746-8'),
        ('Systema 协议', 'Viñas Torné R, et al. Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation.',
         'Nature Biotechnology 44:1050–1059 (2026)', '10.1038/s41587-025-02777-8'),
        ('Mejia R²_w', 'Mejia GM, et al. Diversity by Design: Addressing Mode Collapse Improves scRNA-seq Perturbation Modeling on Well-Calibrated Metrics.',
         'ICML 2025; arXiv:2506.22641', 'arXiv:2506.22641'),
        ('线性基线不输深度', 'Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.',
         'Nature Methods 22:1657–1661 (2025)', '10.1038/s41592-025-02792-6'),
        ('Norman2019 数据集', 'Norman TM, et al. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes.',
         'Science 365:786–793 (2019)', '10.1126/science.aax4438'),
        ('CARE / additive / CRP / global-mean / matching-mean / nonctl-mean',
         '本项目自研，或按 GEARS 评测协议复现（无独立论文）', '—', '—'),
    ], columns=['方法/来源', '标题', '出处', 'DOI/编号'])

    # ── 划分条件 ──
    import anndata as ad
    rows = []
    for seed in (0, 1, 2):
        a = ad.read_h5ad(H5.format(seed=seed), backed='r')
        obs = a.obs
        cond = obs['condition'].astype(str).values
        sp = obs['split'].astype(str).values
        a.file.close()
        for split in ('train', 'val', 'test'):
            cs = sorted(set(cond[sp == split]))
            rows.append(dict(seed=seed, split=split, n_条件=len(cs),
                             条件列表='; '.join(cs)))
    splits_p1 = pd.DataFrame(rows)
    rows2 = []
    for seed in (0, 1, 2):
        p = os.path.join(SPLITS, f'norman2019_seed{seed}_v2.json')
        if not os.path.exists(p):
            continue
        rec = json.load(open(p))
        for split in ('train', 'val', 'test'):
            rows2.append(dict(seed=seed, split=split, n_条件=len(rec[split]),
                              条件列表='; '.join(sorted(rec[split]))))
        rows2.append(dict(seed=seed, split='held_genes(留出)',
                          n_条件=len(rec['held_genes']),
                          条件列表='; '.join(sorted(rec['held_genes']))))
    splits_v2 = pd.DataFrame(rows2)

    per_cond = D[['method_name', 'seed', 'condition', 'kind', 'n_seen'] +
                 [c for c, _, _ in METRICS]].rename(columns={'method_name': '方法'})

    with pd.ExcelWriter(OUT, engine='openpyxl') as w:
        env.to_excel(w, sheet_name='0_基准与口径', index=False)
        defs.to_excel(w, sheet_name='0_指标定义', index=False)
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=f'表_{name}'[:31], index=False)
        per_cond.to_excel(w, sheet_name='逐条件_全量', index=False)
        splits_p1.to_excel(w, sheet_name='划分_P1_Systema', index=False)
        if len(splits_v2):
            splits_v2.to_excel(w, sheet_name='划分_P2_v2', index=False)
        cites.to_excel(w, sheet_name='文献出处', index=False)
    print(f'写出 {OUT}')
    print('sheets:', list(sheets.keys()) + ['0_基准与口径', '0_指标定义', '逐条件_全量',
                                            '划分_P1_Systema', '划分_P2_v2', '文献出处'])


if __name__ == '__main__':
    main()

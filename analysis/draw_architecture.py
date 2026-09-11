"""绘制 PRIME-F 最终模型架构图（双通路 + 融合）。

用法: python3 analysis/draw_architecture.py
输出: figures/PRIME-F_architecture.png
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)

C_EMB = '#DCE9F7'      # 学习式通路
C_EMB_E = '#2B6CB0'
C_RET = '#FDE8D7'      # 检索通路
C_RET_E = '#C05621'
C_FUSE = '#E3F2E1'
C_FUSE_E = '#2F855A'
C_IN = '#F2F2F2'
C_IN_E = '#4A5568'

fig, ax = plt.subplots(figsize=(15.5, 9.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=9, bold=False, r=1.2, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.35,rounding_size={r}',
                       fc=fc, ec=ec, lw=1.4, alpha=alpha, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', zorder=3, linespacing=1.45)
    return (x, y, w, h)


def shape(x, y, text, fs=6.6):
    """在框下方标注张量形状"""
    ax.text(x, y, text, ha='center', va='top', fontsize=fs, color='#4A5568',
            style='italic', zorder=3)


def arrow(p1, p2, color='#333333', lw=1.6, style='-|>', rad=0.0, ls='-'):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14, lw=lw,
                        color=color, connectionstyle=f'arc3,rad={rad}',
                        linestyle=ls, zorder=1.5, shrinkA=1, shrinkB=1)
    ax.add_patch(a)


# ── 标题与输入 ──
ax.text(50, 97, 'PRIME-F (final): two-pathway combinatorial perturbation predictor',
        ha='center', fontsize=14, fontweight='bold')
ax.text(50, 6.6, 'hyperparameters: $H$=64, $K$=100 (α top-$K$), $\\alpha$=0.5 (STRING/GO mix), '
        '$k$=20, $k\'$=15, $w$=0.85 (kNN), $\\gamma_k$=1.0 | dimensions: $N$=5045 (Norman) / '
        '5675 (Replogle), $N_o$=5045 / 5000',
        ha='center', fontsize=8, color='#4A5568')
box(2, 87, 22, 6.5,
    'Input\ncontrol expression $x$ (ctrl mean)\nperturbation set $P=\\{g_1,g_2\\}$',
    C_IN, C_IN_E, fs=8.5)
box(76, 87, 22, 6.5,
    'Output\n$\\hat{x} = \\mu_{ctrl} + \\hat{\\Delta}$\npredicted post-perturbation',
    C_IN, C_IN_E, fs=8.5)

# ── 通路① 学习式嵌入 ──
ax.add_patch(Rectangle((1.5, 47), 97, 36, fc=C_EMB, ec=C_EMB_E, lw=1.6,
                       alpha=0.35, zorder=0))
ax.text(3, 80.5, '① Learned embedding pathway (trainable)', fontsize=11,
        fontweight='bold', color=C_EMB_E)

box(3, 70, 13, 6, 'gene token\n$E_g$ + BN', C_EMB, C_EMB_E, fs=8.5)
shape(9.5, 69.6, '$[N,64]$')
box(19, 73.5, 15, 5, 'co-expression GNN', C_EMB, C_EMB_E, fs=8.5)
box(19, 67.5, 15, 5, 'PPI GNN (STRING$\\geq$400)', C_EMB, C_EMB_E, fs=8.5)
box(19, 61.5, 15, 5, 'GO bipartite GNN\n(obo+gaf)', C_EMB, C_EMB_E, fs=8.5)
box(37, 66, 12, 6, 'gene emb.\n$h_g$\n(learnable $\\lambda$)', C_EMB, C_EMB_E, fs=8.5)
box(51, 66, 16, 6, 'perturbation emb.\n$d_g=proj(h_g)$ + PPI diffusion',
    C_EMB, C_EMB_E, fs=8.0)
shape(59, 65.6, '$[N,64]$')
box(69, 66, 17, 6, 'interaction fusion\n$c=$Fuse$([\\Sigma d;\, d_1\\odot d_2;\, |d_1-d_2|])$',
    C_EMB, C_EMB_E, fs=7.4)
box(88, 66, 11, 6, 'masked $\\alpha$ gate\ntop-$K$ genes\n(1/2-seen only)',
    C_EMB, C_EMB_E, fs=7.6)
box(88, 56.5, 11, 6, 'FiLM decoder\n$\\Delta=MLP([h_g;c;h_g\\odot c])$\n(residual)',
    C_EMB, C_EMB_E, fs=6.8)
shape(93.5, 56.1, '$[B,N_o]$')

arrow((16, 73), (19, 75.5), color=C_EMB_E)
arrow((16, 73), (19, 70), color=C_EMB_E)
arrow((16, 73), (19, 64), color=C_EMB_E)
arrow((34, 75.5), (37, 70), color=C_EMB_E)
arrow((34, 70), (37, 69), color=C_EMB_E)
arrow((34, 64), (37, 68), color=C_EMB_E)
arrow((49, 69), (51, 69), color=C_EMB_E)
arrow((67, 69), (69, 69), color=C_EMB_E)
arrow((86, 69), (88, 69), color=C_EMB_E)
arrow((93.5, 66), (93.5, 62.5), color=C_EMB_E)

# ── 通路② 响应空间检索 ──
ax.add_patch(Rectangle((1.5, 18), 97, 26, fc=C_RET, ec=C_RET_E, lw=1.6,
                       alpha=0.35, zorder=0))
ax.text(3, 41.5, '② Response-space retrieval pathway (training-free)', fontsize=11,
        fontweight='bold', color=C_RET_E)

box(3, 32, 18, 6.5,
    'response bank (train only)\nmeasured single-gene $\\Delta_v$\n(Norman 68 / Replogle 733)',
    C_RET, C_RET_E, fs=7.8)
shape(12, 31.6, '$[N,N_o]$')
box(24, 34.6, 22, 4.0, 'a. graph-neighbor retrieval\nSTRING($\\alpha$)+GO Jaccard top-$k$, mean of measured $\\Delta_v$',
    C_RET, C_RET_E, fs=6.8)
box(24, 29.7, 22, 4.0, 'b. Ridge fallback (no measured neighbour)\ndescriptors $\\to$ de-templated $\\Delta$',
    C_RET, C_RET_E, fs=6.8)
box(24, 24.8, 22, 4.0, 'c. embedding kNN\nSTRING node2vec top-15, $\\cos^3$ weights ($w$=0.85)',
    C_RET, C_RET_E, fs=6.8)
box(49, 29.5, 19, 6.5,
    'd. interaction term\nneighbour-pair measured\ncombo residuals\n$\\Delta_{ij}-\\Delta_i-\\Delta_j$',
    C_RET, C_RET_E, fs=7.2)
box(72, 29.5, 15, 6.5, 'gate $\\gamma_g$\n(neighbour count)\n$\\to \\hat{\\Delta}_{retrieval}$',
    C_RET, C_RET_E, fs=7.8)
shape(79.5, 29.1, '$[N,N_o]$')
arrow((21, 35), (24, 36.6), color=C_RET_E)
arrow((21, 35), (24, 31.7), color=C_RET_E)
arrow((21, 35), (24, 26.8), color=C_RET_E)
arrow((46, 36.6), (49, 34), color=C_RET_E)
arrow((46, 31.7), (49, 32), color=C_RET_E)
arrow((46, 26.8), (49, 31), color=C_RET_E)
arrow((58, 35), (55, 35), color=C_RET_E) if False else None
arrow((68, 32.7), (72, 32.7), color=C_RET_E)

# ── 融合与输出 ──
box(28, 8.5, 44, 6.5,
    'fusion (weights by leave-one-split CV)\n'
    '$\\hat{\\Delta} = 0.7\\,\\hat{\\Delta}_{retrieval} + 0.2\\,\\hat{\\Delta}_{v23} + 0.1\\,\\hat{\\Delta}_{emb}$',
    C_FUSE, C_FUSE_E, fs=9.5, bold=True)
arrow((93.5, 56.5), (72, 15.2), color=C_EMB_E, rad=-0.22)
arrow((79.5, 29.5), (72, 15.2), color=C_RET_E, rad=0.15)
box(13, 8.5, 13, 6.5, 'learned retrieval\nhead (v23)\nattention over bank',
    C_EMB, C_EMB_E, fs=7.6)
arrow((26, 11.75), (28, 11.75), color=C_EMB_E)
box(76, 8.5, 22, 6.5, 'x̂ = μ_ctrl + Δ̂\n(post-perturbation expression)',
    C_IN, C_IN_E, fs=8.5)
shape(87, 8.1, '$[N_o]$')
arrow((72, 11.75), (76, 11.75), color=C_FUSE_E)

# ── 结果注释 ──
ax.text(50, 4.6,
        'Norman2019 (3 splits): 2-gene corr_all_allpert 0.609 (GEARS 0.376) | 0-seen 0.348 (GEARS 0.231)',
        ha='center', fontsize=9.0, style='italic', color='#1A202C')
ax.text(50, 2.7,
        'Replogle K562 (272 unseen): 0.440 (GEARS 0.227) | Adamson2016 corr_all 0.773 (GEARS 0.694)',
        ha='center', fontsize=9.0, style='italic', color='#1A202C')

out = os.path.join(FIG, 'PRIME-F_architecture.png')
plt.savefig(out, dpi=190, bbox_inches='tight', facecolor='white')
print('保存:', out)

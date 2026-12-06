"""Paper figure: saturation I(z) of the Hubble diamond. Posterior bands of the free (spline) model, LCDM and w0wa
best fits, extended into the future (z < 0). Reads results/*.json. Output: figures/fig1_saturation.{pdf,png}"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from closure.paths import load, FIGURES
from closure.trace import saturation_w0wa

os.makedirs(FIGURES, exist_ok=True)
S = ['#257de0', '#f47230', '#00b894']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                     'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
LCDM = (0.6831124964438888, 0.11967861076811989)
W0WA = (0.6775968870631137, 0.12083180119903025, -0.8494187617018063, -0.5605768492264185)
b = load('second_law_bands.json'); z = np.array(b['z']); q = np.array(b['bands'])
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.fill_between(z, q[0], q[4], color=S[0], alpha=0.15, lw=0, label='free model, 95%')
ax.fill_between(z, q[1], q[3], color=S[0], alpha=0.30, lw=0, label='free model, 68%')
ax.plot(z, q[2], color=S[0], lw=1.2)
zp, zf = np.linspace(0, 3, 400), np.linspace(-0.6, 0, 200)
ax.plot(zp, saturation_w0wa(zp, *LCDM), color=INK, lw=1.4, label=r'$\Lambda$CDM')
ax.plot(zf, saturation_w0wa(zf, *LCDM), color=INK, lw=1.4, ls='--')
ax.plot(zp, saturation_w0wa(zp, *W0WA), color=S[1], lw=1.4, label=r'$w_0w_a$ (DESI)')
ax.plot(zf, saturation_w0wa(zf, *W0WA), color=S[1], lw=1.4, ls='--')
ax.axhline(0.4, color=INK2, lw=0.8, ls=':'); ax.text(1.2, 0.408, 'de Sitter (no phantom: I ≤ 2/5)', ha='center', fontsize=7.5, color=INK2)
ax.axhline(0.1, color=INK2, lw=0.8, ls=':'); ax.text(2.95, 0.085, 'matter era', ha='left', fontsize=7.5, color=INK2)
ax.axvline(0, color=INK2, lw=0.6)
ax.text(-0.3, 0.07, 'future', ha='center', fontsize=7.5, color=INK2)
ax.set_xlim(3, -0.6); ax.set_ylim(0.05, 0.45)
ax.set_xlabel('redshift z'); ax.set_ylabel(r'$I=(1-3w_{\rm tot})/10$')
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9), fontsize=8)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(FIGURES, f'fig1_saturation.{ext}'))
print('figure fig1_saturation')

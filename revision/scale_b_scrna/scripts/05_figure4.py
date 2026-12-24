"""Revised Figure 4: patients as units of comparison, no cell-level p-values."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
R = Path('revision/scale_b_scrna/results')

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'savefig.dpi': 400, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 120})

ORDER = ['S2753', 'S2765', 'S3116', 'S2706', 'S2708']
GRP = {'S2753': 'NonWeaned', 'S2765': 'NonWeaned', 'S3116': 'NonWeaned',
       'S2706': 'Weaned', 'S2708': 'Weaned'}
COL = {'NonWeaned': '#C2541A', 'Weaned': '#4A6D8C'}
MRK = {'NonWeaned': 'o', 'Weaned': 's'}

pp = pd.read_csv(R / 'depth_matched_per_patient.csv')
pp = pp[pp['sample'].isin(ORDER)]
pc = pd.read_csv(R / 'patient_cluster_scores.csv')
pc = pc[(pc.seed == 0) & (pc.patient.isin(ORDER))]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.95, 3.3),
                               gridspec_kw=dict(width_ratios=[1.0, 1.22], wspace=0.32))

# ---- Panel A: per-patient score, range over 50 resamplings
axA.axhline(0, color='#BBBBBB', lw=0.8, zorder=0)
for i, s in enumerate(ORDER):
    d = pp[pp['sample'] == s].mean_score
    g = GRP[s]
    axA.vlines(i, d.min(), d.max(), color=COL[g], lw=1.4, zorder=2)
    axA.plot(i, d.mean(), MRK[g], color=COL[g], ms=6, mec='white', mew=0.6, zorder=3)
axA.set_xticks(range(len(ORDER)))
axA.set_xticklabels([f'{s}\n{"NW" if GRP[s]=="NonWeaned" else "W"}' for s in ORDER])
axA.set_ylabel('Hypoxia-signature score\n(5 genes, depth-matched)')
axA.set_title('Patient scores separate by outcome', loc='left')
axA.margins(x=0.12, y=0.18)
for g in ['NonWeaned', 'Weaned']:
    axA.plot([], [], MRK[g], color=COL[g], ms=5, label=f'{g} (n={sum(v==g for v in GRP.values())})')
axA.legend(frameon=False, loc='upper right', handletextpad=0.4, borderpad=0.2)
axA.text(0.0, -0.30, '350 UMI per cell, 50 resamplings; bars span the resampling range',
         transform=axA.transAxes, fontsize=7, color='#6B6B6B')

# ---- Panel B: neutrophil state composition, same patient order
piv = pc.pivot_table(index='patient', columns='cluster', values='n', aggfunc='sum').fillna(0)
piv = piv.reindex(ORDER)
prop = piv.div(piv.sum(axis=1), axis=0) * 100
clusters = sorted(prop.columns, key=lambda c: int(c))
shades = plt.cm.Blues(np.linspace(0.25, 0.92, len(clusters)))
bottom = np.zeros(len(ORDER))
for c, col in zip(clusters, shades):
    v = prop[c].values
    axB.bar(range(len(ORDER)), v, bottom=bottom, color=col, edgecolor='white',
            linewidth=0.5, width=0.72, label=f'{c}')
    lum = 0.299*col[0] + 0.587*col[1] + 0.114*col[2]
    for i, (val, bot) in enumerate(zip(v, bottom)):
        if val >= 15:
            axB.text(i, bot + val/2, f'{c}', ha='center', va='center', fontsize=7,
                     color='white' if lum < 0.6 else '#333333')
    bottom += v
axB.set_xticks(range(len(ORDER)))
axB.set_xticklabels([f'{s}\n{"NW" if GRP[s]=="NonWeaned" else "W"}' for s in ORDER])
axB.set_ylabel('Cells per state (%)')
axB.set_ylim(0, 100)
axB.set_title('The same patients differ in which states they contain', loc='left')
axB.legend(title='Leiden state', frameon=False, loc='center left',
           bbox_to_anchor=(1.005, 0.5), handlelength=1.0, handletextpad=0.5,
           labelspacing=0.25, title_fontsize=8)
axB.text(0.0, -0.30, 'Same depth-matched cells as panel A; NW non-weaned, W weaned',
         transform=axB.transAxes, fontsize=7, color='#6B6B6B')

for ax, L in [(axA, 'a'), (axB, 'b')]:
    ax.text(-0.18, 1.04, L, transform=ax.transAxes, fontweight='bold', fontsize=10,
            ha='left', va='bottom')

out = R / 'Figure4_revised.png'
fig.savefig(out, bbox_inches='tight')
import PIL.Image as I
im = I.open(out)
print(f'saved {out}')
print(f'  pixels {im.size}  -> width at 400 dpi: {im.size[0]/400:.2f} in ({im.size[0]/400*25.4:.0f} mm)')
print(f'  smallest text size used: 7 pt')
print('\npanel A values (mean over 50 seeds, and range):')
for s in ORDER:
    d = pp[pp['sample'] == s].mean_score
    print(f'  {s} {GRP[s]:10s} mean {d.mean():+.4f}  range [{d.min():+.4f}, {d.max():+.4f}]')
print('\npanel B composition (%):'); print(prop.round(1).to_string())

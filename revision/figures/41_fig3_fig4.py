import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 8, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42})
O = 'revision/figures/'; C = {'C1': ('GSE157103', '#0072B2', 'o'), 'C2': ('GSE212861', '#E69F00', 's'), 'C3': ('GSE300696', '#009E73', '^')}; OFF = {'C1': .24, 'C2': .08, 'C3': -.08}
def hg(a, b):
    n, k = len(a), len(b); sp = np.sqrt(((n-1)*a.var(ddof=1) + (k-1)*b.var(ddof=1))/(n+k-2)); d = (a.mean()-b.mean())/sp; J = 1 - 3/(4*(n+k-2)-1); return J*d, J*J*((n+k)/(n*k) + d*d/(2*(n+k)))
def pool(g, v):
    g, v = np.array(g), np.array(v); w = 1/v; Q = (w*(g-(w*g).sum()/w.sum())**2).sum(); k = len(g); t2 = max(0, (Q-k+1)/(w.sum()-(w**2).sum()/w.sum())); w = 1/(v+t2); m = (w*g).sum()/w.sum()
    h = stats.t.ppf(.975, k-1)*np.sqrt(max(1, (w*(g-m)**2).sum()/(k-1))/w.sum()); return m, m-h, m+h
def forest(ax, rows, res, po, italic):
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        for c in C:
            if (r, c) in res: g, lo, hi = res[r, c]; ax.plot([lo, hi], [yy+OFF[c]]*2, color=C[c][1], lw=1); ax.plot(g, yy+OFF[c], C[c][2], color=C[c][1], ms=4)
        if r in po: m, lo, hi = po[r]; ax.plot([lo, hi], [yy-.27]*2, color='black', lw=1.4); ax.plot(m, yy-.27, 'D', color='black', ms=4.5)
        if yy: ax.axhline(yy-.5, color='#E5E5E5', lw=.5, zorder=0)
    ax.axvline(0, color='#6B6B6B', lw=.8, zorder=0); ax.set_yticks(y); ax.set_yticklabels(rows, style='italic' if italic else 'normal'); ax.set_ylim(-.6, len(rows)-.4); ax.tick_params(axis='y', length=0)
H = [Line2D([], [], color=v[1], marker=v[2], ms=4, lw=1, label=v[0]) for v in C.values()] + [Line2D([], [], color='black', marker='D', ms=4.5, lw=1.4, label='Pooled')]
F = {'C1': ('C1_GSE157103_ICU', 'yes'), 'C2': ('C2_GSE212861_SDRA', 'Covid19_SDRA'), 'C3': ('C3_GSE300696_severity', 'Severe-Critical')}
G = ['HIF1A', 'VEGFA', 'SLC2A1', 'LDHA', 'PDK1', 'STAT3', 'MMP9', 'CXCL8', 'TNF']; res, raw = {}, {}
for c, (n, p) in F.items():
    d = pd.read_csv(f'revision/scale_b/norm/lcpm_{n}_primary.tsv', sep='\t'); q = d.group.astype(str) == p; assert q.any() and not q.all()
    for g in G:
        if g in d: m, v = hg(d.loc[q, g], d.loc[~q, g]); raw[g, c] = (m, v); res[g, c] = (m, m-1.96*v**.5, m+1.96*v**.5)
po = {g: pool(*zip(*[raw[g, c] for c in C if (g, c) in raw])) for g in G if sum((g, c) in raw for c in C) == 3}
print(pd.DataFrame(po, index=['pooled', 'lo', 'hi']).T.round(3).to_string()); assert np.allclose(po['HIF1A'], (.708, -.108, 1.524), atol=.002), 'HIF1A does not match the locked result'
f, ax = plt.subplots(figsize=(4.6, 4.7)); forest(ax, G, res, po, True); ax.set_xlabel("Hedges' g (positive = higher in more severe disease)"); f.legend(handles=H, loc='upper center', ncol=4, columnspacing=1.2); f.tight_layout(rect=(0, 0, 1, .95)); f.savefig(O+'Fig3.png', dpi=400); f.savefig(O+'Fig3.pdf')
S = ['Hypoxia', 'Hypoxia without shared', 'Shared genes only', 'TNF-alpha Signaling via NF-kB', 'IL-6/JAK/STAT3 Signaling', 'Inflammatory Response', 'Glycolysis', 'Interferon Alpha Response', 'Interferon Gamma Response']
LAB = ['Hypoxia', 'Hypoxia without shared', '36 shared genes', 'TNF-α/NF-κB', 'IL-6/JAK/STAT3', 'Inflammatory response', 'Glycolysis', 'Interferon alpha', 'Interferon gamma']; nm = dict(zip(S, LAB))
E = pd.read_csv('revision/scale_b/results/singscore_effects.csv').query("mode == 'primary'"); Q = pd.read_csv('revision/scale_b/results/singscore_pooled.csv').query("mode == 'primary'"); K = pd.read_csv(O+'camera_fig4.csv')
r2 = {(nm[r.set], r.contrast): (r.g, r.lo, r.hi) for r in E.itertuples() if r.set in nm}; p2 = {nm[r.set]: (r.pooled, r.lo, r.hi) for r in Q.itertuples() if r.set in nm}
f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 4.9), sharey=True); y = np.arange(len(S))[::-1]
for r in K.itertuples():
    yy = y[S.index(r.set)] + {'C1': .22, 'C2': 0, 'C3': -.22}[r.contrast]; s = 1 if r.direction == 'Up' else -1
    a.plot(s*-np.log10(r.FDR), yy, C[r.contrast][2], ms=4.5, color=C[r.contrast][1], mfc=C[r.contrast][1] if r.correlation == 'fixed' else 'white', mew=1)
for x in (-1, 1): a.axvline(x*-np.log10(.05), color='#6B6B6B', lw=.8, ls='--', zorder=0)
a.axvline(0, color='#6B6B6B', lw=.8, zorder=0); [a.axhline(k-.5, color='#E5E5E5', lw=.5, zorder=0) for k in y if k]; a.set_xlabel('Signed −log10(FDR), CAMERA'); a.margins(x=.06)
forest(b, LAB, r2, p2, False); b.set_xlabel("Hedges' g of patient-level score"); a.tick_params(axis='y', length=0)
for ax, l in ((a, 'a'), (b, 'b')): ax.text(-.02, 1.01, l, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='right')
f.legend(handles=H + [Line2D([], [], color='#444444', marker='o', ls='', ms=4.5, label='Correlation 0.01'), Line2D([], [], color='#444444', marker='o', mfc='white', ls='', ms=4.5, label='Correlation estimated')], loc='upper center', ncol=6, columnspacing=1, handletextpad=.4)
f.tight_layout(rect=(0, 0, 1, .94)); f.savefig(O+'Fig4.png', dpi=400); f.savefig(O+'Fig4.pdf'); print('Fig3 and Fig4 saved')

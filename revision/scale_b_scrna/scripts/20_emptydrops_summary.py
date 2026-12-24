"""Lock `lower` from the ambient diagnostic by a rule fixed in advance, then validate against the authors' cells."""
import glob, itertools, numpy as np, pandas as pd
from pathlib import Path
R = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/emptydrops'); OUT = Path('revision/scale_b_scrna/results')
ITO = '/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat/ito_meta_35759_classified.csv'
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
S = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / 'sum_*.csv'))]); print(f'summaries: {len(S)} of 186'); assert len(S) == 186
def cells(l, lo, s, rep='main'): return pd.read_csv(R / f'cells_{l}_l{lo:03d}_s{s}_{rep}.csv.gz')
libs, lowers = sorted(S.lib.unique()), sorted(S.lower.unique())
same = {l: cells(l, 50, 1).equals(cells(l, 50, 1, 'repeat')) for l in libs}; print('same seed gives identical output:', same)
M = S[S.rep == 'main']; T = lambda c: M.pivot_table(index='lib', columns='lower', values=c, aggfunc='median')
for c in ['ambient_p05', 'n_ambient_window', 'knee', 'tested', 'called_knee', 'called_noretain', 'limited_not_called']:
    print(f'\n{c} (median of 5 seeds):'); print(T(c).round(3).to_string())
D = T('ambient_p05'); ok = [lo for lo in lowers if (D[lo] <= 0.10).all()]
if ok: pick = {l: max(ok) for l in libs}; print(f'\nLOCKED common lower = {max(ok)}')
else:
    pick = {l: max([lo for lo in lowers if D.loc[l, lo] <= 0.10], default=None) for l in libs}; print('\nNO COMMON lower passes; per library (NOT locked):', pick)
m = pd.read_csv(ITO, index_col=0, low_memory=False); m['core'] = m.index.to_series().str.extract(r'([ACGT]{16})')[0].values
PAIR = {'S2646': 'sample1', 'S2706': 'sample2', 'S2708': 'sample3', 'S2753': 'sample4', 'S2765': 'sample5', 'S3116': 'sample7'}
rows = []
for l in libs:
    lo = pick[l]
    if lo is None: continue
    x = [cells(l, lo, s) for s in range(1, 6)]; k = [set(d.barcode[d.fdr_knee <= 0.001]) for d in x]; n = set(x[0].barcode[x[0].fdr_noretain <= 0.001])
    jac = min(len(a & b) / max(len(a | b), 1) for a, b in itertools.combinations(k, 2))
    a = m[m['sample'] == PAIR[l]]; neu = set(a.core[a.cls == 'neutrophil']); au = set(a.core); above = set(x[0].barcode)
    rows.append(dict(lib=l, lower=lo, called=len(k[0]), min_seed_jaccard=round(jac, 4), authors=len(au), authors_called_pct=round(100 * len(au & k[0]) / len(au), 1),
        authors_neut=len(neu), neut_above_lower_pct=round(100 * len(neu & above) / len(neu), 1), neut_called_pct=round(100 * len(neu & k[0]) / len(neu), 1),
        neut_called_noretain_pct=round(100 * len(neu & n) / len(neu), 1), called_not_in_authors=len(k[0] - au)))
V = pd.DataFrame(rows); print('\nvalidation against the authors\' cells:'); print(V.to_string(index=False))
S.sort_values(['lib', 'lower', 'seed', 'rep']).to_csv(OUT / 'emptydrops_grid.csv', index=False); V.to_csv(OUT / 'emptydrops_validation.csv', index=False)

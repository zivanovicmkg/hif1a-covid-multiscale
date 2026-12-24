"""Published Cohen's d vs revised Hedges g, cohort by cohort and gene by gene."""
import numpy as np, pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pub = pd.read_csv('scale_b_bulk/results/per_cohort_gene_stats.csv')
rev = pd.read_csv(OUT / 'effects_scale_b.csv'); rev = rev[rev.pass_ == 'primary']
MAP = {'GSE157103': 'C1_GSE157103_ICU', 'GSE212861': 'C2_GSE212861_SDRA',
       'GSE300696': 'N3_GSE300696_hosp_conv', 'GSE152075': 'N1_GSE152075_infection',
       'GSE171110': 'N2_GSE171110_severe'}
rows = []
for _, p in pub.iterrows():
    c = MAP[p.cohort]
    r = rev[(rev.contrast == c) & (rev.gene == p.gene)]
    rows.append(dict(cohort=p.cohort, comparison=p.comparison, gene=p.gene,
                     revised_contrast=c, published_measure="Cohen d, raw counts, all samples",
                     revised_measure="Hedges g, TMM log2-CPM, one sample per patient",
                     published_d=p.cohens_d,
                     revised_g=float(r.hedges_g.iloc[0]) if len(r) else np.nan,
                     ci_lo=float(r.ci_lo.iloc[0]) if len(r) else np.nan,
                     ci_hi=float(r.ci_hi.iloc[0]) if len(r) else np.nan,
                     note='' if len(r) else 'removed by expression filter'))
t = pd.DataFrame(rows)
t['delta'] = (t.revised_g - t.published_d).round(3)
t['sign_flip'] = np.sign(t.published_d) != np.sign(t.revised_g)
t.loc[t.revised_g.isna(), 'sign_flip'] = False
t.to_csv(OUT / 'published_vs_revised.csv', index=False)
pd.set_option('display.width', 240)
for c in MAP:
    d = t[t.cohort == c]
    print(f'\n=== {c}  {d.comparison.iloc[0]}')
    print(f'  {"gene":8s} {"published d":>12s} {"revised g":>10s} {"95% CI":>18s} {"change":>8s}  flip')
    for _, x in d.iterrows():
        if np.isnan(x.revised_g):
            print(f'  {x.gene:8s} {x.published_d:+12.3f} {"--":>10s} {"(filtered out)":>18s}'); continue
        print(f'  {x.gene:8s} {x.published_d:+12.3f} {x.revised_g:+10.3f} '
              f'[{x.ci_lo:+6.3f},{x.ci_hi:+6.3f}] {x.delta:+8.3f}  {"YES" if x.sign_flip else ""}')
f = t[t.sign_flip]
print(f'\nsign flips: {len(f)} of {int(t.revised_g.notna().sum())} comparable cells')
print(f[['cohort', 'gene', 'published_d', 'revised_g']].to_string(index=False))
print(f"\nremoved by filter: {int(t.revised_g.isna().sum())} cells")
print('\nwritten revision/scale_b/results/published_vs_revised.csv')

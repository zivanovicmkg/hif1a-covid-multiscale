"""Apply the agreed rules: COVID-positive only, one sample per patient (earliest timepoint,
chosen independently of expression), then count eligible contrasts for pooling."""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)
MASTER = '/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed/master_feature_matrix.tsv'

m = pd.read_csv(MASTER, sep='\t')
def meta(g): return pd.read_csv(OUT / f'metadata_{g}.tsv', sep='\t', dtype=str, keep_default_na=False)

# Repair: one GSE300696 row in the published master matrix lost its GSM accession.
# Exactly one sample is unmatched on each side, so it is identified by elimination,
# accepted only if group and visit agree with GEO.
_d = meta('GSE300696')
_miss = m[(m.dataset == 'GSE300696') & (m.GSM.isna())]
_unmatched = sorted(set(_d['Sample_geo_accession']) - set(m.loc[m.dataset == 'GSE300696', 'GSM'].dropna()))
if len(_miss) == 1 and len(_unmatched) == 1:
    _r = _d[_d['Sample_geo_accession'] == _unmatched[0]].iloc[0]
    assert _r['char.visit number'] == _miss['timepoint'].iloc[0], 'visit mismatch, repair aborted'
    assert _r['Sample_title'].split(',')[1].strip() == _miss['severity'].iloc[0], 'group mismatch, repair aborted'
    m.loc[_miss.index[0], 'GSM'] = _unmatched[0]
    print(f"repaired missing accession: {_unmatched[0]}  ({_r['Sample_title']})")
else:
    print(f'no single-candidate repair possible: {len(_miss)} missing, {len(_unmatched)} unmatched')


print('=== samples vs unique titles per cohort (is one sample one patient?)')
for g in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    d = meta(g); print(f'  {g}: {len(d)} samples, {d["Sample_title"].nunique()} unique titles')

# patient id per cohort, from the title, independent of expression
pid = {}
d = meta('GSE212861'); pid['GSE212861'] = dict(zip(d['Sample_geo_accession'],
    d['Sample_title'].str.replace(r'[_\-\s.]*(D0|D7)\s*$', '', regex=True, case=False)))
d = meta('GSE300696'); pid['GSE300696'] = dict(zip(d['Sample_geo_accession'],
    d['Sample_title'].str.split(',').str[2].str.strip()))
order = {'GSE212861': {'D0': 0, 'D7': 1},
         'GSE300696': {'Visit1': 0, 'Visit2': 1, 'Visit3': 2, 'Visit4': 3, 'Visit5': 4}}
tp = {}
d = meta('GSE212861'); tp['GSE212861'] = dict(zip(d['Sample_geo_accession'], d['char.time']))
d = meta('GSE300696'); tp['GSE300696'] = dict(zip(d['Sample_geo_accession'], d['char.visit number']))
sev300 = dict(zip(meta('GSE300696')['Sample_geo_accession'], meta('GSE300696')['char.severity class']))

def earliest(sub, cohort):
    sub = sub.copy()
    sub['pid'] = sub['GSM'].map(pid[cohort])
    sub['ord'] = sub['GSM'].map(tp[cohort]).map(order[cohort])
    sub = sub.sort_values(['pid', 'ord', 'GSM'])
    return sub.drop_duplicates('pid', keep='first')

rows = []
# C1 GSE157103, COVID-positive only, one sample per patient by design
a = m[(m.dataset == 'GSE157103') & (m.disease == 'COVID')]
rows.append(('C1  GSE157103 ICU vs NonICU, COVID only', 'blood', 'severity within COVID+',
             int((a.severity == 'ICU').sum()), int((a.severity == 'NonICU').sum()), len(a), len(a), True))

# C2 GSE212861, earliest timepoint per patient
b = earliest(m[m.dataset == 'GSE212861'], 'GSE212861')
rows.append(('C2  GSE212861 SDRA vs non-SDRA, earliest sample', 'blood', 'severity within COVID+',
             int((b.severity == 'Covid19_SDRA').sum()), int((b.severity == 'Covid19').sum()),
             93, len(b), True))

# C3 GSE300696, hospitalised only, severity class, earliest visit per patient
c = m[m.dataset == 'GSE300696'].copy()
c['sevclass'] = c['GSM'].map(sev300)
c = earliest(c[(c.severity == 'Hospitalized') & (c.sevclass.isin(['Mild-Moderate', 'Severe-Critical']))], 'GSE300696')
rows.append(('C3  GSE300696 Severe-Critical vs Mild-Moderate, earliest visit', 'blood',
             'severity within COVID+', int((c.sevclass == 'Severe-Critical').sum()),
             int((c.sevclass == 'Mild-Moderate').sum()), 346, len(c), True))

# not eligible, reported per cohort only
d1 = m[m.dataset == 'GSE152075']
rows.append(('N1  GSE152075 COVID vs Control', 'nasopharyngeal swab', 'infection status',
             int((d1.severity == 'COVID').sum()), int((d1.severity == 'Control').sum()), 484, 484, False))
d2 = m[m.dataset == 'GSE171110']
rows.append(('N2  GSE171110 Severe vs Healthy', 'blood', 'infection status',
             int((d2.severity == 'Severe').sum()), int((d2.severity == 'Healthy').sum()), 54, 54, False))
d3 = earliest(m[(m.dataset == 'GSE300696')], 'GSE300696')
rows.append(('N3  GSE300696 Hospitalized vs Convalescent', 'blood', 'acute vs recovered',
             int((d3.severity == 'Hospitalized').sum()), int((d3.severity == 'Convalescent').sum()),
             346, len(d3), False))

t = pd.DataFrame(rows, columns=['contrast', 'tissue', 'type', 'n_pos', 'n_neg',
                                'samples_before', 'samples_after', 'pooling_eligible'])
print('\n=== contrasts after applying the agreed rules')
print(t.to_string(index=False))
el = t[t.pooling_eligible & (t.n_pos > 0) & (t.n_neg > 0)]
print(f'\neligible contrasts: {len(el)}  -> pooling {"REQUIRED" if len(el) >= 3 else "NOT performed"} by the agreed rule')
t.to_csv(OUT / 'analysis_sets.csv', index=False)
print('Saved:', OUT / 'analysis_sets.csv')

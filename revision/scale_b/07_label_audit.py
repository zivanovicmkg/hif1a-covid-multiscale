"""Do the group labels in the published analysis matrix agree with GEO for every sample?"""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)
m = pd.read_csv('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed/master_feature_matrix.tsv', sep='\t')
def meta(g): return pd.read_csv(OUT / f'metadata_{g}.tsv', sep='\t', dtype=str, keep_default_na=False)

def geo_label(g):
    d = meta(g)
    if g == 'GSE152075': lab = d['char.sars-cov-2 positivity'].map({'pos': 'COVID', 'neg': 'Control'})
    elif g == 'GSE157103': lab = d['char.icu'].map({'yes': 'ICU', 'no': 'NonICU'})
    elif g == 'GSE171110': lab = d['char.status'].map({'Severe Covid-19': 'Severe', 'Healthy': 'Healthy'})
    elif g == 'GSE212861': lab = d['char.disease state']
    else: lab = d['Sample_title'].str.split(',').str[1].str.strip()
    return dict(zip(d['Sample_geo_accession'], lab))

for g in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    s = m[m.dataset == g].copy()
    s['geo'] = s['GSM'].map(geo_label(g))
    n_nogsm = int(s['GSM'].isna().sum())
    print(f'\n=== {g}: {len(s)} rows | rows without GSM: {n_nogsm}')
    print(pd.crosstab(s['geo'].fillna('(unmatched)'), s['severity'], margins=True))
    ok = s.dropna(subset=['geo'])
    bad = ok[ok['geo'] != ok['severity']]
    print(f'  label disagreements among matched rows: {len(bad)} of {len(ok)}')
    if len(bad):
        print(bad[['GSM', 'severity', 'geo', 'timepoint']].head(10).to_string(index=False))

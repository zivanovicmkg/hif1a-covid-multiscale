"""Where does the Hospitalized/Convalescent label come from, and is source[visit] the GEO visit?"""
import re
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
pd.set_option('display.width', 240)

p = sorted(q for q in ROOT.rglob('*series_matrix*') if 'GSE300696' in q.name)[0]
lines = {}
for line in open(p, 'rt', errors='replace'):
    if line.startswith('!series_matrix_table_begin'): break
    if line.startswith('!Sample_'):
        lines.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
print('GEO sample-level lines:', list(lines))
acc = lines['!Sample_geo_accession']
g = pd.DataFrame({'GSM': acc})
for k in ['!Sample_title', '!Sample_source_name_ch1', '!Sample_description']:
    if k in lines and len(lines[k]) == len(acc):
        g[k.replace('!Sample_', '')] = lines[k]
print('\nfirst 5 GEO titles:'); print(g.head(5).to_string())

s = pd.read_csv(SRC / 'hypoxia_inflammation_panel_collapsed_GSE300696.tsv', sep='\t')
j = s.merge(g, on='GSM', how='inner')
print('\njoined:', len(j))
for gc in [c for c in g.columns if c != 'GSM']:
    print(f'\n--- source[group] x GEO[{gc}] derived token')
    tok = j[gc].astype(str).str.extract(r'(Hospitalized|Convalescent|Hosp|Conv)', expand=False)
    print(pd.crosstab(j['group'], tok, dropna=False).to_string())
    print(f'--- source[visit] x token from GEO[{gc}] visit-like')
    v = j[gc].astype(str).str.extract(r'(Visit\s*\d|V\d)', expand=False)
    if v.notna().any(): print(pd.crosstab(j['visit'], v, dropna=False).to_string())
    sub = j[gc].astype(str).str.extract(r'(patient\s*\d+|P\d+|subject\s*\d+)', expand=False)
    if sub.notna().any():
        print(f'--- source[subject] equals token from GEO[{gc}]:',
              int((j['subject'].astype(str).str.replace(r'\s+', '', regex=True).str.lower()
                   == sub.str.replace(r'\s+', '', regex=True).str.lower()).sum()), 'of', len(j))
print('\n--- is source[visit] the per-subject rank of GEO visit number?')
if 'visit number' in [c for c in g.columns]: pass

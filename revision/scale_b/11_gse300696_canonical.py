"""Canonical GSE300696 metadata from GEO titles; how far the published columns deviate."""
import re
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
pd.set_option('display.width', 240)

p = sorted(q for q in ROOT.rglob('*series_matrix*') if 'GSE300696' in q.name)[0]
L = {}
for line in open(p, 'rt', errors='replace'):
    if line.startswith('!series_matrix_table_begin'): break
    if line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
g = pd.DataFrame({'GSM': L['!Sample_geo_accession'], 'title': L['!Sample_title'],
                  'desc': L['!Sample_description']})
parts = g.title.str.split(',', expand=True)
g[['t_disease', 't_group', 't_patient', 't_visit']] = parts.iloc[:, :4]
g['lib'] = g.desc.str.extract(r'Library name:\s*(\S+)')
g['lib_patient'] = g.lib.str.extract(r'C19-(C\d+)-')
g['lib_visit'] = g.lib.str.extract(r'-(\w+)$')
print('GEO rows:', len(g))
print('\ngroups:', dict(g.t_group.value_counts()))
print('distinct patients from title:', g.t_patient.nunique())
print('samples per patient:', dict(g.groupby("t_patient").size().value_counts().sort_index()))
pg = g.groupby('t_patient').t_group.nunique()
print('patients appearing in BOTH groups:', int((pg > 1).sum()))
print('\ntitle visit x library visit:')
print(pd.crosstab(g.t_visit, g.lib_visit, dropna=False).to_string())
print('\npatient id title vs library:', int((g.t_patient.str.extract(r'(\d+)', expand=False).astype(int)
      == g.lib_patient.str.extract(r'(\d+)', expand=False).astype(int)).sum()), 'of', len(g))

s = pd.read_csv(SRC / 'hypoxia_inflammation_panel_collapsed_GSE300696.tsv', sep='\t')
print('\nsource columns sample:'); print(s[['GSM', 'group', 'subject', 'visit']].head(8).to_string())
j = s.merge(g, on='GSM', how='inner')
print('\nagreement on', len(j), 'joined samples:')
print('  group  :', int((j.group == j.t_group).sum()))
print('  visit  :', int((j.visit.str.replace(' ', '') == j.t_visit.str.replace(' ', '')).sum()))
print('  subject:', int((j.subject.astype(str).str.lower().str.replace(' ', '')
                         == j.t_patient.str.lower().str.replace(' ', '')).sum()))
print('\ndistinct subject values in source:', s.subject.nunique())
print('source subject examples:', list(s.subject.astype(str).unique()[:8]))

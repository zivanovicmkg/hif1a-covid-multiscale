"""Is source[subject] the title patient under another format, and source[visit] its per-patient rank?"""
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
g[['t_disease', 't_group', 't_patient', 't_visit']] = g.title.str.split(',', expand=True).iloc[:, :4]
g['lib'] = g.desc.str.extract(r'Library name:\s*(\S+)')
g['lib_pnum'] = g.lib.str.extract(r'C19-C0*(\d+)-')
g['t_pnum'] = g.t_patient.str.extract(r'patient0*(\d+)')
bad = g[g.lib_pnum.isna() | g.t_pnum.isna()]
print('rows where a patient id could not be parsed:', len(bad))
if len(bad): print(bad[['GSM', 'title', 'desc']].head(10).to_string())
ok = g.dropna(subset=['lib_pnum', 't_pnum'])
print('patient id title == library:', int((ok.t_pnum == ok.lib_pnum).sum()), 'of', len(ok))

# per-patient rank of the GEO visit
g['vnum'] = g.t_visit.str.extract(r'(\d+)').astype(int)
g['rank'] = g.groupby('t_patient').vnum.rank(method='first').astype(int)

s = pd.read_csv(SRC / 'hypoxia_inflammation_panel_collapsed_GSE300696.tsv', sep='\t')
print('\nsource head:'); print(s[['GSM', 'group', 'subject', 'visit']].head(6).to_string())
print('distinct source subjects:', s.subject.nunique(),
      '| examples:', list(s.subject.astype(str).unique()[:6]))
j = s.merge(g, on='GSM', how='inner')
j['s_pnum'] = j.subject.astype(str).str.extract(r'0*(\d+)')
j['s_vnum'] = j.visit.astype(str).str.extract(r'(\d+)').astype(float)
print('\njoined:', len(j))
print('  subject number == title patient number :', int((j.s_pnum == j.t_pnum).sum()))
print('  source visit == per-patient rank       :', int((j.s_vnum == j['rank']).sum()))
print('  source visit == title visit            :', int((j.s_vnum == j.vnum).sum()))
print('  group == title group                   :', int((j.group == j.t_group).sum()))
mis = j[j.group != j.t_group]
if len(mis): print('\ngroup mismatches:'); print(mis[['GSM', 'group', 't_group', 't_patient', 't_visit']].to_string())

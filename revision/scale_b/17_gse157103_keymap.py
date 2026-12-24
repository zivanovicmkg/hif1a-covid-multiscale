"""Build and validate the GSM -> expression-column map for GSE157103. No computation yet."""
import re
from pathlib import Path
import pandas as pd
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
RAW = ROOT / 'GSE157103/raw_data/GSE157103_genes.ec.tsv'

L = {}
mp = ROOT / 'GSE157103/metadata/metadata_GSE157103.tsv'
sm = ROOT / 'GSE157103/metadata/sample_map_GSE157103.tsv'
p = sorted(q for q in ROOT.rglob('*series_matrix*') if 'GSE157103' in q.name)[0]
for line in open(p, 'rt', errors='replace'):
    if line.startswith('!series_matrix_table_begin'): break
    if line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
acc = L['!Sample_geo_accession']
g = pd.DataFrame({'GSM': acc, 'title': L['!Sample_title'], 'desc': L['!Sample_description']})
ch = [v for v in L['!Sample_characteristics_ch1'] if False]
for row in [L[k] for k in L if k == '!Sample_characteristics_ch1']:
    pass
print('GEO samples:', len(g))
print(g.head(4).to_string())

hdr = open(RAW, 'rt').readline().rstrip('\n').split('\t')
print('\nraw header fields:', len(hdr))
print('first 8:', hdr[:8])
print('last 4 :', hdr[-4:])
with open(RAW, 'rt') as fh:
    fh.readline()
    rows = [fh.readline().split('\t')[0] for _ in range(4)]
print('first gene ids:', rows)

cols = hdr[1:]
by_desc = dict(zip(g.desc.str.strip(), g.GSM))
by_title = dict(zip(g.title.str.strip(), g.GSM))
m, unmatched_cols = {}, []
for c in cols:
    c0 = c.strip()
    gsm = by_desc.get(c0) or by_title.get(c0)
    if gsm is None: unmatched_cols.append(c0)
    else: m.setdefault(gsm, []).append(c0)
dup = {k: v for k, v in m.items() if len(v) > 1}
print('\nexpression columns:', len(cols))
print('columns mapped to a GSM:', len(cols) - len(unmatched_cols))
print('unmatched columns:', len(unmatched_cols), unmatched_cols[:6])
print('GSMs with more than one column:', len(dup), list(dup.items())[:4])
print('GEO samples with no column:', len(set(g.GSM) - set(m)), sorted(set(g.GSM) - set(m))[:6])
out = pd.DataFrame({'GSM': list(m), 'expr_col': [v[0] for v in m.values()]})
out = out.merge(g, on='GSM')
Path('revision/scale_b/results').mkdir(parents=True, exist_ok=True)
out.to_csv('revision/scale_b/results/gse157103_keymap.tsv', sep='\t', index=False)
print('\nwritten:', len(out), 'rows -> revision/scale_b/results/gse157103_keymap.tsv')

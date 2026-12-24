"""Exact offset between the GSM a row claims and the sample its expression column belongs to."""
import gzip, re
from collections import Counter
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')

def geo(gse):
    p = sorted(q for q in ROOT.rglob('*series_matrix*') if gse in q.name)[0]
    op = gzip.open if p.suffix == '.gz' else open
    L = {}
    with op(p, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('!series_matrix_table_begin'): break
            if line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
    acc = L['!Sample_geo_accession']
    keys = {}          # candidate expression-column name -> GEO index
    idx = {a: i for i, a in enumerate(acc)}
    for field in ['!Sample_title', '!Sample_description']:
        if len(L.get(field, [])) != len(acc): continue
        for i, v in enumerate(L[field]):
            v = v.strip()
            m = re.match(r'Library name:\s*(\S+)$', v)
            cands = {m.group(1)} if m else {v, v.split()[0], v.split(',')[0]}
            for c in cands:
                if c and c not in keys: keys[c] = i
    return idx, keys, len(acc)

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    s = pd.read_csv(SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv', sep='\t')
    idx, keys, n = geo(gse)
    offs, unresolved = Counter(), []
    for gsm, es in s[['GSM', 'expr_sample']].dropna(subset=['GSM']).values.tolist():
        es = str(es).strip()
        if gsm not in idx: continue
        if es in keys: offs[keys[es] - idx[gsm]] += 1
        else:
            unresolved.append((gsm, es))
    print(f'\n=== {gse}  geo samples {n}  rows {len(s)}')
    print('  offset distribution (0 = correct):', dict(sorted(offs.items())))
    print('  expr_sample not found among GEO names:', len(unresolved), unresolved[:3])

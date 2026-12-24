"""Does expr_sample point at the GSM's own expression column, or at its neighbour's?"""
import gzip, re
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
pd.set_option('display.width', 240)

def geo(gse):
    p = sorted(q for q in ROOT.rglob('*series_matrix*') if gse in q.name)[0]
    op = gzip.open if p.suffix == '.gz' else open
    L = {}
    with op(p, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('!series_matrix_table_begin'): break
            if line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
    d = pd.DataFrame({'GSM': L['!Sample_geo_accession'], 'title': L['!Sample_title']})
    for k in ['!Sample_description', '!Sample_supplementary_file_1', '!Sample_relation']:
        if k in L and len(L[k]) == len(d): d[k.replace('!Sample_', '')] = L[k]
    d['order'] = range(len(d))
    return d

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    f = SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv'
    s = pd.read_csv(f, sep='\t')
    g = geo(gse)
    print(f'\n=== {gse}   source rows {len(s)}   geo rows {len(g)}')
    if 'expr_sample' not in s.columns:
        print('  no expr_sample column'); continue
    print('  expr_sample examples:', list(s.expr_sample.astype(str).unique()[:4]))
    print('  GEO description examples:', list(g.get('description', pd.Series(dtype=str)).astype(str).unique()[:2]))
    j = s.merge(g, on='GSM', how='inner')
    lib = j.get('description', pd.Series([None]*len(j))).astype(str).str.extract(r'Library name:\s*(\S+)', expand=False)
    es = j.expr_sample.astype(str)
    same = int((es == lib).sum())
    print(f'  expr_sample == own library name: {same} of {len(j)}')
    if same < len(j):
        g2 = g.set_index('order')
        shifted = j['order'].map(lambda o: None if o-1 < 0 else
                  str(g2.loc[o-1, 'description']) if 'description' in g2.columns else None)
        libprev = pd.Series(shifted).str.extract(r'Library name:\s*(\S+)', expand=False)
        print(f'  expr_sample == PREVIOUS sample library name: {int((es.values == libprev.values).sum())} of {len(j)}')
        bad = j[es != lib][['GSM', 'expr_sample', 'title']].head(5)
        print(bad.to_string())

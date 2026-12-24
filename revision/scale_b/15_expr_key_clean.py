"""Is expr_sample the GSM's own expression column, or the neighbour's? No column-name collisions."""
import gzip, re
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')

def norm(x):
    s = str(x).strip()
    m = re.match(r'Library name:\s*(\S+)$', s)
    return m.group(1) if m else s

def geo(gse):
    p = sorted(q for q in ROOT.rglob('*series_matrix*') if gse in q.name)[0]
    op = gzip.open if p.suffix == '.gz' else open
    L = {}
    with op(p, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('!series_matrix_table_begin'): break
            if line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
    acc = L['!Sample_geo_accession']
    out = {}
    for i, a in enumerate(acc):
        t = norm(L['!Sample_title'][i]) if len(L.get('!Sample_title', [])) == len(acc) else None
        d = norm(L['!Sample_description'][i]) if len(L.get('!Sample_description', [])) == len(acc) else None
        out[a] = {'i': i, 'title': t, 'desc': d}
    return out, acc

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    s = pd.read_csv(SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv', sep='\t')
    G, acc = geo(gse)
    rows = s[['GSM', 'expr_sample']].dropna(subset=['GSM']).values.tolist()
    own = prev = nxt = unmatched = 0
    examples = []
    for gsm, es in rows:
        es = norm(es)
        if gsm not in G: continue
        i = G[gsm]['i']
        def vals(k):
            if k < 0 or k >= len(acc): return set()
            r = G[acc[k]]; return {r['title'], r['desc']} - {None}
        if es in vals(i): own += 1
        elif es in vals(i - 1): prev += 1
        elif es in vals(i + 1): nxt += 1
        else:
            unmatched += 1
            if len(examples) < 3: examples.append((gsm, es, G[gsm]['title'], G[gsm]['desc']))
    print(f'\n=== {gse}  compared {own+prev+nxt+unmatched}')
    print(f'  expr_sample == own sample      : {own}')
    print(f'  expr_sample == previous sample : {prev}')
    print(f'  expr_sample == next sample     : {nxt}')
    print(f'  no match at all                : {unmatched}')
    for e in examples: print('   ', e)

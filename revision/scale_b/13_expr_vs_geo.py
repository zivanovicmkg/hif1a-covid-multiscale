"""Is the expression in the panel files bound to the correct GSM? Compare against GEO itself."""
import gzip, re
from pathlib import Path
import pandas as pd
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
pd.set_option('display.width', 200)

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    hits = sorted(q for q in ROOT.rglob('*series_matrix*') if gse in q.name)
    print(f'\n=== {gse}  matrix file: {hits[0].name if hits else None}')
    if not hits: continue
    op = gzip.open if hits[0].suffix == '.gz' else open
    n, started = 0, False
    with op(hits[0], 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('!series_matrix_table_begin'): started = True; continue
            if line.startswith('!series_matrix_table_end'): break
            if started and line.strip(): n += 1
    print(f'  expression rows inside series matrix: {n}')
    print('  other data files for this series:')
    for q in sorted(ROOT.rglob('*')):
        if gse in q.name and q.is_file() and 'series_matrix' not in q.name:
            print(f'    {q.relative_to(ROOT)}  ({q.stat().st_size/1e6:.1f} MB)')

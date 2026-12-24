"""Parse GEO series matrices for the five bulk cohorts: what each cohort compares,
what tissue, and whether any patient contributes more than one sample."""
import re, pandas as pd
from pathlib import Path

BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
OUT = Path('revision/scale_b/results'); OUT.mkdir(parents=True, exist_ok=True)
EXPECT = {'GSE152075': 484, 'GSE157103': 123, 'GSE171110': 54, 'GSE212861': 93, 'GSE300696': 346}
PID = re.compile(r'(patient|subject|donor|individual|participant|pair|id)', re.I)
TIME = re.compile(r'(visit|time|day|week|timepoint|collection)', re.I)

def parse(path):
    rows = {}
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.startswith('!Sample_'): continue
            parts = [p.strip().strip('"') for p in line.rstrip('\n').split('\t')]
            key, vals = parts[0][1:], parts[1:]
            if not vals: continue
            if key == 'Sample_characteristics_ch1':
                sub = {}
                for i, v in enumerate(vals):
                    k, _, val = v.partition(':')
                    sub.setdefault(k.strip() or 'char', {})[i] = val.strip()
                for k, d in sub.items():
                    col = f'char.{k}'; n = 2
                    while col in rows: col = f'char.{k}.{n}'; n += 1
                    rows[col] = d
            elif key in ('Sample_geo_accession', 'Sample_title', 'Sample_source_name_ch1',
                         'Sample_description', 'Sample_organism_ch1'):
                rows[key] = dict(enumerate(vals))
    return pd.DataFrame(rows)

for g, exp in EXPECT.items():
    hits = sorted(BASE.glob(f'{g}/**/*series_matrix*'))
    print(f'\n{"="*90}\n{g}  expected N = {exp}')
    if not hits:
        print('  SERIES MATRIX NOT FOUND'); continue
    df = parse(hits[0])
    print(f'  file: {hits[0].relative_to(BASE)} | parsed samples: {len(df)} | '
          f'{"MATCH" if len(df) == exp else "MISMATCH vs manuscript"}')
    if 'Sample_source_name_ch1' in df:
        print('  source/tissue:', dict(df['Sample_source_name_ch1'].value_counts().head(5)))
    for c in [c for c in df.columns if c.startswith('char.')]:
        vc = df[c].value_counts()
        tag = ''
        if PID.search(c) and len(vc) < len(df): tag = f'  <== REPEATED SAMPLES: {len(vc)} unique for {len(df)} samples'
        if TIME.search(c): tag += '  <== TIME/VISIT FIELD'
        print(f'  {c:38s} {len(vc):4d} unique | {dict(list(vc.items())[:6])}{tag}')
    df.to_csv(OUT / f'metadata_{g}.tsv', sep='\t', index=False)
print(f'\nSaved per-cohort metadata tables to {OUT}')

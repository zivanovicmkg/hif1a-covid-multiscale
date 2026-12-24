"""What actually entered the Scale B analysis: the merged matrix the published script reads."""
import re, pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)

src = Path('scale_b_bulk/scripts/16_scale_b_rigorous.py').read_text()
cands = [c for c in re.findall(r"['\"]([^'\"]*\.(?:tsv|csv|txt))['\"]", src)]
print('path-like strings in the script:', cands)
found = [Path(c) for c in cands if Path(c).exists()]
if not found:
    for c in cands:
        hits = list(Path('/home/marko-b2').glob(f'**/{Path(c).name}'))
        if hits: found.append(hits[0]); print('resolved by name:', hits[0]); break
if not found:
    raise SystemExit('merged input file not found; print the script header to locate it')
f = found[0]; print('using:', f)

df = pd.read_csv(f, sep='\t')
print('rows:', len(df), '| columns:', list(df.columns)[:14], '...')
idcol = next((c for c in df.columns if c.lower() in ('sample', 'sample_id', 'gsm', 'geo_accession', 'title')), df.columns[0])
print('id column:', idcol)
print('\n=== samples by cohort and severity label')
print(pd.crosstab(df['dataset'], df['severity'], margins=True))

g = df[df['dataset'] == 'GSE157103'].copy()
g['prefix'] = g[idcol].astype(str).str.split('_').str[0].str.upper()
print('\n=== GSE157103 in the merged input: prefix x severity')
print(pd.crosstab(g['prefix'], g['severity'], margins=True))

meta = pd.read_csv(OUT / 'metadata_GSE157103.tsv', sep='\t', dtype=str, keep_default_na=False)
in_geo = set(meta['Sample_title'].str.strip())
in_merged = set(g[idcol].astype(str).str.strip())
print(f'\nGEO samples {len(in_geo)} | merged samples {len(in_merged)}')
print('in GEO but not in merged:', sorted(in_geo - in_merged)[:12])
print('in merged but not in GEO:', sorted(in_merged - in_geo)[:12])

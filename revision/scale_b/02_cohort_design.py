"""Cross-tabs of the design fields, and whether sample titles reveal repeated patients."""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)
def load(g): return pd.read_csv(OUT / f'metadata_{g}.tsv', sep='\t', dtype=str)

d = load('GSE157103')
print('GSE157103  disease state x icu')
print(pd.crosstab(d['char.disease state'], d['char.icu'], margins=True))
print('  titles:', d['Sample_title'].head(6).tolist())

d = load('GSE212861')
print('\nGSE212861  disease state x time')
print(pd.crosstab(d['char.disease state'], d['char.time'], margins=True))
print('  titles:', d['Sample_title'].head(10).tolist())
b = d['Sample_title'].str.replace(r'[_\-\s.]*(D0|D7|day\s?[07])\s*$', '', regex=True, case=False)
print(f'  unique title stems after stripping D0/D7: {b.nunique()} of {len(d)}')

d = load('GSE300696')
print('\nGSE300696  visit number x severity class')
print(pd.crosstab(d['char.visit number'], d['char.severity class'], margins=True))
print('\nGSE300696  visit number x severity scale')
print(pd.crosstab(d['char.visit number'], d['char.severity scale'], margins=True))
print('  titles:', d['Sample_title'].head(10).tolist())
b = d['Sample_title'].str.replace(r'[_\-\s.]*V(isit)?\s?[1-5]\s*$', '', regex=True, case=False)
print(f'  unique title stems after stripping visit: {b.nunique()} of {len(d)}')

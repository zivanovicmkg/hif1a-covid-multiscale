"""Patient-level structure behind the samples: who is repeated, and across which groups."""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)
def load(g): return pd.read_csv(OUT / f'metadata_{g}.tsv', sep='\t', dtype=str, keep_default_na=False)

print('=== GSE300696')
d = load('GSE300696')
p = d['Sample_title'].str.split(',', expand=True)
d['grp'], d['pid'] = p[1].str.strip(), p[2].str.strip()
print(f'samples {len(d)} | unique patients {d.pid.nunique()} | groups {sorted(d.grp.unique())}')
print(pd.crosstab(d['grp'], d['char.visit number'], margins=True))
both = d.groupby('pid')['grp'].nunique()
print(f'patients appearing in more than one group: {(both > 1).sum()} of {len(both)}')
print('samples per patient:', d.groupby("pid").size().value_counts().sort_index().to_dict())
print(pd.crosstab(d['grp'], d['char.severity class'], margins=True))

print('\n=== GSE212861')
d = load('GSE212861')
d['pid'] = d['Sample_title'].str.replace(r'[_\-\s.]*(D0|D7)\s*$', '', regex=True, case=False)
print(f'samples {len(d)} | unique patients {d.pid.nunique()}')
print('samples per patient:', d.groupby("pid").size().value_counts().sort_index().to_dict())
st = d.groupby('pid')['char.disease state'].nunique()
print(f'patients changing disease state between D0 and D7: {(st > 1).sum()} of {len(st)}')
print(pd.crosstab(d['char.disease state'], d['char.time'], margins=True))

print('\n=== GSE157103  (ICU status from title vs characteristic)')
d = load('GSE157103')
d['prefix'] = d['Sample_title'].str.split('_').str[0]
d['icu_title'] = d['Sample_title'].str.contains('NonICU', case=False).map({True: 'no', False: 'yes'})
print(pd.crosstab(d['prefix'], d['char.icu'], margins=True))
print('title-derived ICU equals the icu characteristic for all samples:',
      bool((d['icu_title'] == d['char.icu']).all()))

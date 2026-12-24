"""Patient identity for GSE212861 from GEO titles, and whether disease state changes over time."""
import pandas as pd
from pathlib import Path
km = pd.read_csv(Path('revision/scale_b/results/keymap_GSE212861.tsv'), sep='\t')
pd.set_option('display.width', 220)

ex = km.title.astype(str).str.replace(r'D[Oo]$', 'D0', regex=True) \
        .str.extract(r'^(?P<pid>\d+)[_\-]?D(?P<day>\d+)$')
print('NOTE: GEO titles 22_DO and 61_DO carry the letter O for day zero; normalised to D0.')
km = pd.concat([km, ex], axis=1)
print('rows:', len(km), '| parsed:', int(km.pid.notna().sum()))
if km.pid.isna().any():
    print('unparsed titles:', list(km.loc[km.pid.isna(), "title"].unique()))
print('distinct patients:', km.pid.nunique())
print('samples per patient:', dict(km.groupby("pid").size().value_counts().sort_index()))
print('\nday x disease_state:')
print(pd.crosstab(km.day, km.disease_state, dropna=False).to_string())
chg = km.groupby('pid').disease_state.nunique()
print('\npatients whose disease_state changes between days:', int((chg > 1).sum()))
if (chg > 1).any():
    print(km[km.pid.isin(chg[chg > 1].index)][['GSM', 'title', 'disease_state', 'day']].to_string())
print('\nbatch x day:'); print(pd.crosstab(km.batch, km.day, dropna=False).to_string())
two = km.groupby('pid').size()
print('\npatients with both days:', int((two == 2).sum()), '| with one day only:', int((two == 1).sum()))
d0_only = [p for p, s in km.groupby('pid').day.apply(set).items() if s == {'0'}]
d7_only = [p for p, s in km.groupby('pid').day.apply(set).items() if s == {'7'}]
print('D0 only:', len(d0_only), '| D7 only:', len(d7_only))
km.to_csv('revision/scale_b/results/keymap_GSE212861_patients.tsv', sep='\t', index=False)
print('written keymap_GSE212861_patients.tsv')

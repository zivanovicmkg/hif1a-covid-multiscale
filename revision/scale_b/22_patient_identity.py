"""Patient identity per cohort, derived from GEO only. No analysis sets yet."""
import re
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    km = pd.read_csv(OUT / f'keymap_{gse}.tsv', sep='\t')
    print(f'\n=== {gse}  rows {len(km)}')
    print('  title examples :', list(km.title.astype(str).unique()[:4]))
    if 'desc' in km.columns:
        print('  desc examples  :', list(km.desc.astype(str).unique()[:4]))
    print('  distinct titles:', km.title.nunique(), '| distinct columns:', km.expr_col.nunique())
    pats = {
        'patientNNN/individualNNN': r'(patient\d+|individual\d+)',
        'library C19-[CR]NNN'     : r'C19-([CR]\d+)-',
        'leading token before _'  : r'^([A-Za-z]+_\d+)_',
        'alnum prefix'            : r'^([A-Za-z]+\d+)',
    }
    for name, rx in pats.items():
        for field in ['title', 'desc']:
            if field not in km.columns: continue
            ex = km[field].astype(str).str.extract(rx, expand=False)
            if ex.notna().sum() == 0: continue
            print(f'  {name:26s} from {field:5s}: parsed {int(ex.notna().sum())}/{len(km)}'
                  f'  distinct {ex.nunique()}  max samples/patient {int(ex.value_counts().max())}')

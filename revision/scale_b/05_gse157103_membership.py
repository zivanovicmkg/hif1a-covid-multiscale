"""Which GSE157103 samples entered the analysis, joined on GSM, and are any of them non-COVID."""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)

m = pd.read_csv('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed/master_feature_matrix.tsv', sep='\t')
g = m[m['dataset'] == 'GSE157103'].copy()
print('merged rows:', len(g))
print('\n=== merged file, disease x severity')
print(pd.crosstab(g['disease'].fillna('(missing)'), g['severity'], margins=True))

meta = pd.read_csv(OUT / 'metadata_GSE157103.tsv', sep='\t', dtype=str, keep_default_na=False)
meta['prefix'] = meta['Sample_title'].str.split('_').str[0].str.upper()
j = g.merge(meta[['Sample_geo_accession', 'Sample_title', 'prefix', 'char.disease state', 'char.icu']],
            left_on='GSM', right_on='Sample_geo_accession', how='left', indicator=True)
print('\njoin result:', j['_merge'].value_counts().to_dict())
print('\n=== analysed samples: GEO disease state x analysis label')
print(pd.crosstab(j['char.disease state'].fillna('(unmatched)'), j['severity'], margins=True))
print('\n=== analysed samples: title prefix x analysis label')
print(pd.crosstab(j['prefix'].fillna('(unmatched)'), j['severity'], margins=True))

missing = set(meta['Sample_geo_accession']) - set(g['GSM'])
print(f'\nin GEO but not analysed: {len(missing)}')
print(meta[meta['Sample_geo_accession'].isin(missing)][
      ['Sample_geo_accession', 'Sample_title', 'char.disease state', 'char.icu']].to_string(index=False))
j.to_csv(OUT / 'gse157103_membership.tsv', sep='\t', index=False)
print('\nSaved:', OUT / 'gse157103_membership.tsv')

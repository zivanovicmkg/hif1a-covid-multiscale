"""For panel genes with several Ensembl ids in GSE300696: how are counts distributed?"""
import pandas as pd
from pathlib import Path
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
f = ROOT / 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_expected_count.tsv'
d = pd.read_csv(f, sep='\t', index_col=0)
d.columns = [str(c).strip().strip('"') for c in d.columns]
d = d[[c for c in d.columns if c != 'ID']].apply(pd.to_numeric, errors='coerce').dropna(how='any')
sym = d.index.str.split('_').str[-1]
pd.set_option('display.width', 200)
for g in ['TNF', 'LDHA']:
    rows = d[sym == g]
    tot = rows.sum(axis=1)
    share = tot / tot.sum() * 100 if tot.sum() > 0 else tot
    print(f'\n=== {g}: {len(rows)} ids, total counts {tot.sum():.3e}')
    print(pd.DataFrame({'total_counts': tot.round(1), 'share_%': share.round(2),
                        'mean_per_sample': rows.mean(axis=1).round(2)}).to_string())
print('\n--- all panel genes: number of ids and share of the largest')
for g in ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']:
    rows = d[sym == g]
    tot = rows.sum(axis=1)
    top = (tot.max() / tot.sum() * 100) if tot.sum() > 0 else float('nan')
    print(f'  {g:8s} ids {len(rows):2d}  total {tot.sum():12.1f}  largest id carries {top:6.2f} %')

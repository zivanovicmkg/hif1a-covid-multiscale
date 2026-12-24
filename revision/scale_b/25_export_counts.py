"""Export per-contrast raw count matrices (all genes, selected samples) for edgeR."""
import pandas as pd
from pathlib import Path
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
OUT = Path('revision/scale_b/results'); EXP = Path('revision/scale_b/counts'); EXP.mkdir(exist_ok=True)
ANNOT = {'Geneid','Chr','Start','End','Strand','Length','#symbol','symbol','gene','Sample_sheet','ID'}
RAWFILE = {
 'GSE152075': 'GSE152075/raw_data/GSE152075_raw_counts_GEO.txt',
 'GSE157103': 'GSE157103/raw_data/GSE157103_genes.ec.tsv',
 'GSE171110': 'GSE171110/raw_data/GSE171110_Data_RNAseq_raw_counts_geo.txt',
 'GSE212861': 'GSE212861/raw_data/GSE212861_Counts_1stPaper.txt',
 'GSE300696': 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_expected_count.tsv',
}
SETS = {'C1_GSE157103_ICU':('GSE157103','icu'), 'C2_GSE212861_SDRA':('GSE212861','disease_state'),
        'C3_GSE300696_severity':('GSE300696','severity_class'), 'N3_GSE300696_hosp_conv':('GSE300696','grp'),
        'N1_GSE152075_infection':('GSE152075','sars-cov-2_positivity'), 'N2_GSE171110_severe':('GSE171110','status')}

cache = {}
def load(gse):
    if gse in cache: return cache[gse]
    path = ROOT / RAWFILE[gse]
    for sep in ['\t', r'\s+', ',']:
        probe = pd.read_csv(path, sep=sep, index_col=0, engine='python', nrows=3)
        if probe.shape[1] >= 5: break
    d = pd.read_csv(path, sep=sep, index_col=0, engine='python')
    d.index = d.index.astype(str).str.strip('"').str.strip()
    d.columns = [str(c).strip().strip('"') for c in d.columns]
    d = d[[c for c in d.columns if c not in ANNOT]].apply(pd.to_numeric, errors='coerce')
    d = d.loc[:, d.notna().any()]
    before = len(d)
    d = d.dropna(how='any')
    if len(d) < before: print(f'  {gse}: dropped {before-len(d)} non-numeric or incomplete rows')
    if d.index.str.contains('_').all() and d.index.str.startswith('ENSG').any():
        sym = d.index.str.split('_').str[-1]
        print(f'  {gse}: composite gene ids mapped to symbols, e.g. {d.index[0]} -> {sym[0]}')
        d.index = sym
    dups = int(d.index.duplicated().sum())
    if dups:
        PANEL = ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']
        vc = d.index.value_counts()
        hit = {g: int(vc.get(g, 0)) for g in PANEL if vc.get(g, 0) > 1}
        print(f'  {gse}: {dups} duplicated symbols; counts summed per symbol')
        print(f'  {gse}: panel genes with several ids: {hit if hit else "none"}')
        d = d.groupby(level=0).sum()
    cache[gse] = d
    print(f'  loaded {gse}: {d.shape}')
    return d

for name, (gse, col) in SETS.items():
    s = pd.read_csv(OUT / f'set_{name}.tsv', sep='\t')
    m = load(gse)
    missing = [c for c in s.expr_col if c not in m.columns]
    assert not missing, f'{name}: columns absent from matrix {missing[:5]}'
    sub = m[list(s.expr_col)]
    sub.columns = list(s.GSM)
    sub.to_csv(EXP / f'counts_{name}.tsv', sep='\t')
    s[['GSM', col]].rename(columns={col: 'group'}).to_csv(EXP / f'pheno_{name}.tsv', sep='\t', index=False)
    print(f'{name:26s} genes {sub.shape[0]:6d}  samples {sub.shape[1]:4d}  '
          f'min lib {sub.sum().min():.3e}  max lib {sub.sum().max():.3e}')

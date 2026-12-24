"""Which transform did each cohort use? Same calibration, cohort by cohort."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
SRC = ROOT / 'Multi_cohort_analysis/processed'
GENES = ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']

FILES = {
 'GSE152075': ['GSE152075/raw_data/GSE152075_raw_counts_GEO.txt'],
 'GSE171110': ['GSE171110/raw_data/GSE171110_Data_RNAseq_raw_counts_geo.txt',
               'GSE171110/raw_data/GSE171110_Data_RNAseq_norm_counts_geo.txt',
               'GSE171110/processed/GSE171110_expression_clean.tsv'],
 'GSE212861': ['GSE212861/processed/GSE212861_counts_clean.tsv',
               'GSE212861/raw_data/GSE212861_Counts_1stPaper.txt'],
}

def load(path):
    for sep in ['\t', ' ', ',']:
        try:
            d = pd.read_csv(ROOT / path, sep=sep, index_col=0, engine='python', nrows=5)
            if d.shape[1] >= 5: break
        except Exception: continue
    d = pd.read_csv(ROOT / path, sep=sep, index_col=0, engine='python')
    d.index = d.index.astype(str).str.strip('"').str.strip()
    d.columns = [str(c).strip().strip('"') for c in d.columns]
    num = d.apply(pd.to_numeric, errors='coerce')
    keep = [c for c in num.columns if num[c].notna().any()]
    dropped = [c for c in d.columns if c not in keep]
    if dropped: print('    non-numeric columns dropped:', dropped[:5], f'({len(dropped)})')
    return num[keep]

for gse, paths in FILES.items():
    s = pd.read_csv(SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv', sep='\t')
    pub = s.set_index('GSM')
    pairs = s[['GSM', 'expr_sample']].dropna().values.tolist()
    print(f'\n=== {gse}  published rows {len(s)}')
    for path in paths:
        try: raw = load(path)
        except Exception as e: print(f'  {Path(path).name}: load failed {e}'); continue
        present = [g for g in GENES if g in raw.index]
        use = [(a, str(b).strip()) for a, b in pairs if str(b).strip() in raw.columns]
        print(f'  {Path(path).name}: {raw.shape}, panel genes {len(present)}, usable samples {len(use)}')
        if not present or not use: continue
        sub = raw.loc[present]
        lib = raw.sum(axis=0)
        cpm = sub.div(lib, axis=1) * 1e6
        for name, M in {'as-is': sub, 'log2(x+1)': np.log2(sub.clip(lower=0) + 1),
                        'CPM': cpm, 'log2(CPM+1)': np.log2(cpm + 1)}.items():
            d = [abs(float(M.loc[g, c]) - float(pub.loc[a, g]))
                 for a, c in use for g in present if g in pub.columns]
            print(f'    {name:12s} max |diff| = {max(d):.3e}  median = {np.median(d):.3e}')

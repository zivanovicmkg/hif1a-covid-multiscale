"""Do the per-cohort source panel files carry GEO-correct group labels?
Audits the source files (not the master matrix) against the GEO series matrices."""
import gzip, re
from pathlib import Path
import pandas as pd
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
pd.set_option('display.width', 220)

def read_geo(gse):
    hits = [p for p in ROOT.rglob('*series_matrix*') if gse in p.name]
    if not hits: return None, None
    p = sorted(hits)[0]
    op = gzip.open if p.suffix == '.gz' else open
    acc, chars = [], []
    with op(p, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('!Sample_geo_accession'):
                acc = re.findall(r'"([^"]*)"', line)
            elif line.startswith('!Sample_characteristics_ch1'):
                chars.append(re.findall(r'"([^"]*)"', line))
            elif line.startswith('!series_matrix_table_begin'):
                break
    d = pd.DataFrame({'GSM': acc})
    for row in chars:
        if len(row) != len(acc): continue
        keys = {v.split(':')[0].strip() for v in row if ':' in v}
        if len(keys) == 1:
            k = keys.pop()
            d[k] = [v.split(':', 1)[1].strip() if ':' in v else None for v in row]
    return d, p.name

for gse in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    f = SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv'
    g, fname = read_geo(gse)
    print(f'\n=== {gse}  source={f.exists()}  geo={fname}')
    if not f.exists() or g is None: continue
    s = pd.read_csv(f, sep='\t')
    print('  source rows:', len(s), '| GEO rows:', len(g), '| GSM missing in source:', int(s.GSM.isna().sum()))
    print('  GEO characteristic fields:', [c for c in g.columns if c != 'GSM'])
    j = s.merge(g, on='GSM', how='outer', indicator=True)
    print('  join:', dict(j._merge.value_counts()))
    def col(name, side):
        suf = '_x' if side == 'src' else '_y'
        if name + suf in j.columns: return j[name + suf]
        if name in j.columns: return j[name]
        return None
    for sc in [c for c in ['group', 'disease', 'severity', 'visit', 'time', 'subject'] if c in s.columns]:
        for gc in [c for c in g.columns if c != 'GSM']:
            a, b = col(sc, 'src'), col(gc, 'geo')
            if a is None or b is None: continue
            ct = pd.crosstab(a, b, dropna=False)
            if ct.shape[0] <= 6 and ct.shape[1] <= 8:
                print(f'  --- source[{sc}] x GEO[{gc}]'); print(ct.to_string())

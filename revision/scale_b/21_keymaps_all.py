"""Verified GSM -> expression-column maps for all five cohorts, with GEO phenotype."""
import re
from pathlib import Path
import pandas as pd
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
OUT = Path('revision/scale_b/results'); OUT.mkdir(parents=True, exist_ok=True)

RAWFILE = {
 'GSE152075': 'GSE152075/raw_data/GSE152075_raw_counts_GEO.txt',
 'GSE157103': 'GSE157103/raw_data/GSE157103_genes.ec.tsv',
 'GSE171110': 'GSE171110/raw_data/GSE171110_Data_RNAseq_raw_counts_geo.txt',
 'GSE212861': 'GSE212861/raw_data/GSE212861_Counts_1stPaper.txt',
 'GSE300696': 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_expected_count.tsv',
}
ANNOT = {'Geneid', 'Chr', 'Start', 'End', 'Strand', 'Length', '#symbol', 'symbol', 'gene', ''}

def geo(gse):
    p = sorted(q for q in ROOT.rglob('*series_matrix*') if gse in q.name)[0]
    L, ch = {}, []
    for line in open(p, 'rt', errors='replace'):
        if line.startswith('!series_matrix_table_begin'): break
        if line.startswith('!Sample_characteristics_ch1'): ch.append(re.findall(r'"([^"]*)"', line))
        elif line.startswith('!Sample_'): L.setdefault(line.split('\t')[0], re.findall(r'"([^"]*)"', line))
    acc = L['!Sample_geo_accession']
    d = pd.DataFrame({'GSM': acc, 'title': L['!Sample_title']})
    if len(L.get('!Sample_description', [])) == len(acc): d['desc'] = L['!Sample_description']
    for row in ch:
        if len(row) != len(acc): continue
        keys = {v.split(':')[0].strip() for v in row if ':' in v}
        if len(keys) == 1:
            k = keys.pop().replace(' ', '_')
            d[k] = [v.split(':', 1)[1].strip() if ':' in v else None for v in row]
    return d

def header(path):
    line = open(ROOT / path, 'rt').readline().rstrip('\n')
    for sep in ['\t', ',', ' ']:
        f = [x.strip().strip('"') for x in line.split(sep)]
        if len(f) > 5: return [x for x in f if x not in ANNOT]
    return []

for gse, rel in RAWFILE.items():
    g = geo(gse)
    cols = header(rel)
    cand = {}
    for _, r in g.iterrows():
        toks = set()
        for field in ['title', 'desc']:
            v = str(r.get(field, '')).strip()
            if not v or v == 'nan': continue
            m = re.match(r'Library name:\s*(\S+)$', v)
            toks |= {m.group(1)} if m else {v, v.split()[0], v.split(',')[0]}
        for t in toks:
            if t: cand.setdefault(t, set()).add(r.GSM)
    mapped, ambiguous, unmatched = {}, [], []
    for c in cols:
        hit = cand.get(c)
        if not hit: unmatched.append(c)
        elif len(hit) > 1: ambiguous.append((c, sorted(hit)))
        else: mapped[next(iter(hit))] = c
    multi = {}
    for gsm, c in mapped.items(): multi.setdefault(gsm, []).append(c)
    print(f'\n=== {gse}  GEO {len(g)}  expression columns {len(cols)}')
    print(f'  mapped one-to-one : {len(mapped)}')
    print(f'  ambiguous columns : {len(ambiguous)} {ambiguous[:3]}')
    print(f'  unmatched columns : {len(unmatched)} {unmatched[:5]}')
    print(f'  GEO without column: {len(set(g.GSM) - set(mapped))} {sorted(set(g.GSM) - set(mapped))[:5]}')
    km = pd.DataFrame({'GSM': list(mapped), 'expr_col': list(mapped.values())}).merge(g, on='GSM')
    km.to_csv(OUT / f'keymap_{gse}.tsv', sep='\t', index=False)
    print(f'  written {len(km)} rows; GEO fields: {[c for c in g.columns if c not in ("GSM","title","desc")]}')

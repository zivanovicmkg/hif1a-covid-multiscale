"""Final analysis sets, built only from verified GEO keymaps."""
import pandas as pd
from pathlib import Path
OUT = Path('revision/scale_b/results')
pd.set_option('display.width', 220)
sets = {}

def report(name, df, group_col, pos, neg, patient_col=None):
    d = df[df[group_col].isin([pos, neg])].copy()
    n_pos, n_neg = int((d[group_col] == pos).sum()), int((d[group_col] == neg).sum())
    line = f'{name:28s} {pos} n={n_pos}  vs  {neg} n={n_neg}   total {len(d)}'
    if patient_col:
        dup = int((d.groupby(patient_col).size() > 1).sum())
        line += f'   patients {d[patient_col].nunique()}  with >1 sample {dup}'
        assert dup == 0, f'{name}: {dup} patients contribute more than one sample'
    print(line)
    d[['GSM', 'expr_col', group_col] + ([patient_col] if patient_col else [])] \
        .to_csv(OUT / f'set_{name}.tsv', sep='\t', index=False)
    sets[name] = (n_pos, n_neg)

# C1  GSE157103, COVID-19 only, ICU vs NonICU
k = pd.read_csv(OUT / 'keymap_GSE157103.tsv', sep='\t')
k['pid'] = k.title
report('C1_GSE157103_ICU', k[k.disease_state == 'COVID-19'], 'icu', 'yes', 'no', 'pid')

# C2  GSE212861, earliest sample per patient, SDRA vs non-SDRA
k = pd.read_csv(OUT / 'keymap_GSE212861_patients.tsv', sep='\t')
e = k.sort_values('day').groupby('pid', as_index=False).first()
report('C2_GSE212861_SDRA', e, 'disease_state', 'Covid19_SDRA', 'Covid19', 'pid')

# C3  GSE300696, Hospitalized only, earliest visit per patient, severity class
k = pd.read_csv(OUT / 'keymap_GSE300696.tsv', sep='\t')
k['pid'] = k.title.str.extract(r'(patient\d+|individual\d+)', expand=False)
k['grp'] = k.title.str.split(',').str[1]
k['vnum'] = k.visit_number.str.extract(r'(\d+)').astype(int)
h = k[k.grp == 'Hospitalized'].sort_values('vnum').groupby('pid', as_index=False).first()
report('C3_GSE300696_severity', h, 'severity_class', 'Severe-Critical', 'Mild-Moderate', 'pid')

# N3  GSE300696, Hospitalized vs Convalescent, earliest visit per patient
e = k.sort_values('vnum').groupby('pid', as_index=False).first()
report('N3_GSE300696_hosp_conv', e, 'grp', 'Hospitalized', 'Convalescent', 'pid')

# N1  GSE152075, infection status
k = pd.read_csv(OUT / 'keymap_GSE152075.tsv', sep='\t'); k['pid'] = k.title
report('N1_GSE152075_infection', k, 'sars-cov-2_positivity', 'pos', 'neg', 'pid')

# N2  GSE171110, severe COVID vs healthy
k = pd.read_csv(OUT / 'keymap_GSE171110.tsv', sep='\t'); k['pid'] = k.title
report('N2_GSE171110_severe', k, 'status', 'Severe Covid-19', 'Healthy', 'pid')

print('\npatient-level control for GSE300696:', pd.read_csv(OUT / 'set_N3_GSE300696_hosp_conv.tsv', sep='\t').pid.nunique(), 'patients (209 expected)')

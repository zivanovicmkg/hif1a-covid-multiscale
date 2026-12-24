"""Discrimination within genotype strata, manuscript control vs in-fold predictions."""
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

PRIV = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scale_d')
OUT = Path('revision/scale_d/results')
df = pd.read_excel('/home/marko-b2/genetika_COVID19_v2.xlsx').dropna(subset=['godine']).reset_index(drop=True)
P = pd.read_csv(PRIV / 'scale_d_loocv_predictions.csv')
assert len(P) == len(df), 'row mismatch'
y = P['y'].values
rows = []
for snp in ['rs11549465', 'rs41508050']:
    for gv, gl in [(0, 'CC'), (1, 'CT/TT')]:
        m = (df[snp] == gv).values
        r = {'SNP': snp, 'genotype': gl, 'n': int(m.sum()), 'events': int(y[m].sum())}
        for col in ['11pred_leaky', '11pred_infold', 'age_SpO2_infold']:
            r[col] = (round(roc_auc_score(y[m], P[col].values[m]), 3)
                      if m.sum() >= 5 and len(set(y[m])) == 2 else 'NA')
        rows.append(r)
    m = df[snp].isna().values
    rows.append({'SNP': snp, 'genotype': 'no genotype', 'n': int(m.sum()), 'events': int(y[m].sum()),
                 '11pred_leaky': 'NA', '11pred_infold': 'NA', 'age_SpO2_infold': 'NA'})
res = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(res.to_string(index=False))
print('\nManuscript: rs11549465 CC AUC 0.82, CT/TT AUC 0.90 (n=11)')
res.to_csv(OUT / 'stratified_by_genotype.csv', index=False)
print('Saved:', OUT / 'stratified_by_genotype.csv')

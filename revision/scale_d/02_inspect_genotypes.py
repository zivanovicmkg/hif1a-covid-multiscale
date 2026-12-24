"""Read-only: column list, genotype coding, death by genotype, mean predicted risk."""
import pandas as pd
from pathlib import Path
F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
PRIV = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scale_d')
raw = pd.read_excel(F); df = raw.dropna(subset=['godine']).reset_index(drop=True)
print('Columns:', list(raw.columns))
print('\nsmrtni_ishod:', df['smrtni_ishod'].value_counts(dropna=False).to_dict())
for s in ['rs11549465', 'rs41508050']:
    print(f'\n=== {s} | dtype {df[s].dtype} | non-missing {df[s].notna().sum()} of {len(df)}')
    print('values:', df[s].value_counts(dropna=False).sort_index().to_dict())
    print(pd.crosstab(df[s].fillna(-9), df['smrtni_ishod'].fillna(-9), margins=True).to_string())
p = pd.read_csv(PRIV / 'scale_d_loocv_predictions.csv')
print(f"\nMean predicted risk: 11pred_infold {p['11pred_infold'].mean():.3f} | "
      f"age_SpO2_infold {p['age_SpO2_infold'].mean():.3f} | event rate {p['y'].mean():.3f}")

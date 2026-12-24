"""Read-only reproduction of 12_scale_d_final.py (lines 68-157). Writes nothing."""
import pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss, confusion_matrix

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OLD = Path('/home/marko-b2/COVID_AI_Project/03_External_Validation/scale_d_final')
feats = ['godine','pol','SAT_O2','pO2','DM','HTA','HOBP','neuroloska_dg','maligna_Dg','HRI','vakcinacija']

raw = pd.read_excel(F)
print('Rows in xlsx:', len(raw), '| missing godine:', int(raw['godine'].isna().sum()))
df = raw.dropna(subset=['godine']).reset_index(drop=True)
df['severe_outcome'] = ((df['HFV']==1)|(df['MV']==1)|(df['smrtni_ishod']==1)).astype(int)
X = df[feats].copy(); y = df['severe_outcome'].values
print('N =', len(df), '| events =', int(y.sum()))
print('Missing per feature:', {c: int(X[c].isna().sum()) for c in feats if X[c].isna().any()})
for c in X.columns:
    if X[c].isna().any():
        X[c] = X[c].fillna(X[c].median())
Xs = StandardScaler().fit_transform(X.values)
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=42)
p = cross_val_predict(lr, Xs, y, cv=LeaveOneOut(), method='predict_proba')[:, 1]
auc = roc_auc_score(y, p)
fpr, tpr, thr = roc_curve(y, p); i = np.argmax(tpr - fpr); yp = (p >= thr[i]).astype(int)
tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
rng = np.random.RandomState(42); b = []
for _ in range(1000):
    idx = rng.choice(len(y), len(y), replace=True)
    if len(np.unique(y[idx])) < 2:
        continue
    b.append(roc_auc_score(y[idx], p[idx]))
print(f'NEW  AUC {auc:.3f} CI {np.percentile(b,2.5):.3f}-{np.percentile(b,97.5):.3f} '
      f'AP {average_precision_score(y,p):.3f} Brier {brier_score_loss(y,p):.3f} thr {thr[i]:.3f} '
      f'Sens {tp/(tp+fn):.3f} Spec {tn/(tn+fp):.3f} NPV {tn/(tn+fn):.3f}')
old = pd.read_csv(OLD / 'Table_D_final_metrics.csv')
print('OLD:'); print(old[['N','N_events','AUC','AUC_CI_low','AUC_CI_high','AP','Brier',
                          'Optimal_threshold','Sensitivity','Specificity','NPV']].to_string(index=False))
op = pd.read_csv(OLD / 'scale_d_final_predictions.csv')
if len(op) == len(p):
    print('Old prediction rows:', len(op), '| max |dp| =', float(np.max(np.abs(op['predicted_proba'].values - p))))
else:
    print('ROW COUNT DIFFERS:', len(op), 'vs', len(p))

"""Which rounding convention reproduces the manuscript tables?
A = banker's rounding (script 06)  B = half-up  C = half-up with double rounding of p (4 then 3 decimals)"""
import pandas as pd
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from scipy.stats import mannwhitneyu, fisher_exact

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OUT = Path('revision/scale_d/results')
df = pd.read_excel(F).dropna(subset=['godine']).reset_index(drop=True)
d = df['smrtni_ishod'] == 1; S, D = df[~d], df[d]
MODE = 'A'

def dec(s): return len(s.split('.')[1]) if '.' in s else 0
def q(v, nd): return Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
def f(v, s):
    nd = dec(s)
    if pd.isna(v): return 'NA'
    if MODE == 'A': return f'{v:.{nd}f}'
    if MODE == 'D': return str(q(v, 0)) if nd == 0 else f'{v:.{nd}f}'
    return str(q(v, nd))
def pf(p, s):
    if MODE in ('C', 'D'): p = float(q(p, 4))
    if p < 0.001: return '<0.001'
    return f'{p:.3f}' if MODE == 'A' else str(q(p, 3))

def cont(col, lab, m):
    a, b, t = S[col].dropna(), D[col].dropna(), df[col].dropna()
    got = []
    for ser, k in [(t, 0), (a, 3), (b, 6)]:
        got += [f(ser.median(), m[k]), f(ser.quantile(.25), m[k+1]), f(ser.quantile(.75), m[k+2])]
    got.append(pf(mannwhitneyu(a, b, alternative='two-sided')[1], m[9]))
    return {'var': lab, 'manuscript': ' '.join(m), 'computed': ' '.join(got),
            'status': 'MATCH' if got == list(m) else 'DIFF'}

def cat(col, lab, m):
    n, ns, nd = int(df[col].sum()), int(S[col].sum()), int(D[col].sum())
    p = fisher_exact([[nd, len(D)-nd], [ns, len(S)-ns]])[1]
    got = [str(n), f(100*n/len(df), m[1]), str(ns), f(100*ns/len(S), m[3]),
           str(nd), f(100*nd/len(D), m[5]), pf(p, m[6])]
    return {'var': lab, 'manuscript': ' '.join(m), 'computed': ' '.join(got),
            'status': 'MATCH' if got == list(m) else 'DIFF'}

T1C = [('godine','Age',['67','58','75','65','56','71','75','63','81','0.002'])]
T1D = [('pol','Male sex',['55','59.1','41','64.1','14','48.3','0.176']),
       ('DM','Diabetes',['27','29.0','13','20.3','14','48.3','0.013']),
       ('HTA','Hypertension',['61','65.6','42','65.6','19','65.5','1.000']),
       ('HOBP','COPD/asthma',['3','3.2','2','3.1','1','3.4','1.000']),
       ('neuroloska_dg','Neurological',['9','9.7','2','3.1','7','24.1','0.004']),
       ('maligna_Dg','Malignancy',['5','5.4','1','1.6','4','13.8','0.032']),
       ('HRI','Chronic renal insuff.',['3','3.2','0','0.0','3','10.3','0.028']),
       ('vakcinacija','Vaccination',['27','29.0','18','28.1','9','31.0','0.808'])]
T2C = [('RTG_score','Chest X-ray',['8','7','12','8','6','9','14','12','16','<0.001']),
       ('SAT_O2','SpO2',['90','86.2','92','92','88.8','93','86','77.2','90','<0.001']),
       ('pO2','pO2',['7.5','6.3','8.0','7.5','6.8','8.1','6.2','5.4','7.7','0.003']),
       ('leukociti','Leukocytes',['8.5','6.1','10.9','8.5','5.9','10.3','9.2','6.9','12.2','0.274']),
       ('limfociti','Lymphocytes',['0.7','0.6','0.9','0.7','0.6','0.9','0.6','0.5','1.1','0.937']),
       ('trombociti','Platelets',['208','160','268','222','175','288','176','134','247','0.011']),
       ('CRP','CRP',['90.5','50.6','146.4','88.8','41.6','129.5','94.3','80.6','171.5','0.143']),
       ('LDH','LDH',['757','611','928','732','593','899','999','648','1200','0.005']),
       ('ddimer','D-dimer',['1.0','0.6','1.9','0.8','0.6','1.6','1.2','0.8','3.2','0.027']),
       ('feritin','Ferritin',['899','446','1483','853','420','1313','965','461','1651','0.353']),
       ('IL6','IL-6',['70','32.6','102','61.6','32.5','89.9','80','39.4','174.2','0.087']),
       ('urea','Urea',['7.4','5.5','10.8','6.9','5.5','9.6','9.7','6.7','16.3','0.006']),
       ('kreatinin','Creatinine',['87','73','114','82','72','103','110','80','156','0.006']),
       ('AST','AST',['41','28.5','60','38','28','49','53','38.5','65.8','0.031']),
       ('pct','Procalcitonin',['0.1','0.1','0.2','0.1','0.0','0.1','0.2','0.1','0.3','0.012']),
       ('pBNP','proBNP',['446.5','157','1135','302','117','835','610','380','2237','0.023'])]

for mode in 'ABCD':
    MODE = mode
    t1 = pd.DataFrame([cont(*x) for x in T1C] + [cat(*x) for x in T1D])
    t2 = pd.DataFrame([cont(*x) for x in T2C])
    print(f'MODE {mode}: Table 1 DIFF {int((t1.status=="DIFF").sum())}/{len(t1)} | '
          f'Table 2 DIFF {int((t2.status=="DIFF").sum())}/{len(t2)} | total {int((t1.status=="DIFF").sum()+(t2.status=="DIFF").sum())}')
    for t in (t1, t2):
        for _, r in t[t.status == 'DIFF'].iterrows():
            print(f'      {r["var"]:22s} manuscript[{r["manuscript"]}]  computed[{r["computed"]}]')
    if mode in ('B', 'D'):
        nm = 'tables_corrected_halfup.csv' if mode == 'B' else 'tables_manuscript_convention.csv'
        pd.concat([t1.assign(table='T1'), t2.assign(table='T2')]).to_csv(OUT / nm, index=False)
        print('   saved:', nm)
print('Saved (mode B = correctly rounded values for the revision):', OUT / 'tables_correct_rounding.csv')

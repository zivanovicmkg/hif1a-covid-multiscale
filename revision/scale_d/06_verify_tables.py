"""Recompute Tables 1, 2 and S4 from source data and compare with the manuscript."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, fisher_exact

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_excel(F).dropna(subset=['godine']).reset_index(drop=True)
d = df['smrtni_ishod'] == 1
S, D = df[~d], df[d]
print(f'N={len(df)} survived={len(S)} died={len(D)}\n')

def dec(s): return len(s.split('.')[1]) if '.' in s else 0
def f(v, s): return 'NA' if pd.isna(v) else f'{v:.{dec(s)}f}'
def pf(p, s): return ('<0.001' if p < 0.001 else f'{p:.3f}')

def cont(col, lab, m):
    a, b = S[col].dropna(), D[col].dropna(); t = df[col].dropna()
    p = mannwhitneyu(a, b, alternative='two-sided')[1]
    got, exp, ok = [], list(m), []
    for ser, (med, q1, q3) in [(t, m[0:3]), (a, m[3:6]), (b, m[6:9])]:
        got += [f(ser.median(), med), f(ser.quantile(.25), q1), f(ser.quantile(.75), q3)]
    got.append(pf(p, m[9]))
    ok = [g == e for g, e in zip(got, exp)]
    return {'var': lab, 'n_missing': int(df[col].isna().sum()),
            'manuscript': f'{exp[0]} ({exp[1]}-{exp[2]}) | {exp[3]} ({exp[4]}-{exp[5]}) | {exp[6]} ({exp[7]}-{exp[8]}) | p={exp[9]}',
            'computed':   f'{got[0]} ({got[1]}-{got[2]}) | {got[3]} ({got[4]}-{got[5]}) | {got[6]} ({got[7]}-{got[8]}) | p={got[9]}',
            'status': 'MATCH' if all(ok) else 'DIFF'}

def cat(col, lab, m):
    n, ns, nd = int(df[col].sum()), int(S[col].sum()), int(D[col].sum())
    p = fisher_exact([[nd, len(D)-nd], [ns, len(S)-ns]])[1]
    got = [str(n), f'{100*n/len(df):.1f}', str(ns), f'{100*ns/len(S):.1f}', str(nd), f'{100*nd/len(D):.1f}', pf(p, m[6])]
    return {'var': lab, 'n_missing': int(df[col].isna().sum()),
            'manuscript': f'{m[0]} ({m[1]}) | {m[2]} ({m[3]}) | {m[4]} ({m[5]}) | p={m[6]}',
            'computed':   f'{got[0]} ({got[1]}) | {got[2]} ({got[3]}) | {got[4]} ({got[5]}) | p={got[6]}',
            'status': 'MATCH' if got == list(m) else 'DIFF'}

T1 = [cont('godine','Age',['67','58','75','65','56','71','75','63','81','0.002'])] + [
     cat(c, l, m) for c, l, m in [
     ('pol','Male sex',('55','59.1','41','64.1','14','48.3','0.176')),
     ('DM','Diabetes',('27','29.0','13','20.3','14','48.3','0.013')),
     ('HTA','Hypertension',('61','65.6','42','65.6','19','65.5','1.000')),
     ('HOBP','COPD/asthma',('3','3.2','2','3.1','1','3.4','1.000')),
     ('neuroloska_dg','Neurological',('9','9.7','2','3.1','7','24.1','0.004')),
     ('maligna_Dg','Malignancy',('5','5.4','1','1.6','4','13.8','0.032')),
     ('HRI','Chronic renal insuff.',('3','3.2','0','0.0','3','10.3','0.028')),
     ('vakcinacija','Vaccination',('27','29.0','18','28.1','9','31.0','0.808'))]]

T2 = [cont(c, l, m) for c, l, m in [
     ('RTG_score','Chest X-ray',['8','7','12','8','6','9','14','12','16','<0.001']),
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
     ('pBNP','proBNP',['446.5','157','1135','302','117','835','610','380','2237','0.023'])]]

S4 = [cat(c, l, m) for c, l, m in [
     ('antibiotik','Antibiotic',('93','100.0','64','100.0','29','100.0','1.000')),
     ('kortiko_th','Corticosteroids',('92','98.9','63','98.4','29','100.0','1.000')),
     ('O2','Oxygen therapy',('93','100.0','64','100.0','29','100.0','1.000')),
     ('favipiravir','Favipiravir',('38','40.9','29','45.3','9','31.0','0.256')),
     ('remdesivir','Remdesivir',('17','18.3','11','17.2','6','20.7','0.774')),
     ('tocilizumab','Tocilizumab',('0','0.0','0','0.0','0','0.0','1.000')),
     ('MV','Mechanical ventilation',('9','9.7','0','0.0','9','31.0','<0.001')),
     ('HFV','High-flow',('19','20.4','1','1.6','18','62.1','<0.001'))]]

pd.set_option('display.width', 400); pd.set_option('display.max_colwidth', 95)
for nm, tb in [('TABLE 1', T1), ('TABLE 2', T2), ('TABLE S4', S4)]:
    t = pd.DataFrame(tb)
    print(f'=== {nm}  (total | survived | died)')
    print(t.to_string(index=False)); print(f'  DIFF rows: {(t.status=="DIFF").sum()} of {len(t)}\n')
    t.to_csv(OUT / f'verify_{nm.lower().replace(" ","")}.csv', index=False)

print('=== Therapies in data but NOT in manuscript Table S4')
for c in ['olumiant','kineret','vitamin_c','antibiotik_prehosp','antivirotik_prehosp','pronizon_prehosp']:
    v = df[c]
    print(f'  {c}: n={int(v.sum()) if v.notna().any() else 0} of {int(v.notna().sum())} recorded '
          f'| survived {int(S[c].sum())} | died {int(D[c].sum())}')

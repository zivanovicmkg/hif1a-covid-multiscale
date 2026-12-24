"""Genotype-mortality association (both SNPs) and HWE. Aggregate counts only."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, chi2
from scipy.stats.contingency import odds_ratio

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_excel(F).dropna(subset=['godine']).reset_index(drop=True)

def assoc(label, cd, cn, rd, rn):
    t = np.array([[cd, cn - cd], [rd, rn - rd]])      # rows: carriers, reference; cols: died, survived
    p = fisher_exact(t, alternative='two-sided')[1]
    r = odds_ratio(t, kind='conditional'); ci = r.confidence_interval(0.95)
    sample_or = (t[0,0]*t[1,1]) / (t[0,1]*t[1,0])
    return {'analysis': label, 'carrier_deaths': cd, 'carrier_n': cn, 'ref_deaths': rd, 'ref_n': rn,
            'OR_conditional': r.statistic, 'CI_low': ci.low, 'CI_high': ci.high,
            'OR_sample': sample_or, 'fisher_p': p}

rows = []
for s in ['rs11549465', 'rs41508050']:
    d = df[df[s].notna()]
    c, r = d[d[s] == 1], d[d[s] == 0]
    rows.append(assoc(f'{s} actual data', int(c.smrtni_ishod.sum()), len(c), int(r.smrtni_ishod.sum()), len(r)))
# Hypothesis 12: which table reproduces the manuscript (OR 0.18, CI 0.004-1.39, p 0.095)?
rows.append(assoc('rs11549465 as in manuscript (28/78)', 1, 11, 28, 78))
rows.append(assoc('rs11549465 missing genotype counted as CC (28/82)', 1, 11, 28, 82))
res = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(res.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

def hwe_exact(het, hom1, hom2):
    """Wigginton et al. 2005 exact HWE test."""
    homr, homc = min(hom1, hom2), max(hom1, hom2)
    rare = 2*homr + het; n = het + homr + homc
    probs = np.zeros(rare + 1)
    mid = rare * (2*n - rare) // (2*n)
    if mid % 2 != rare % 2: mid += 1
    probs[mid] = 1.0
    h, r_, c_ = mid, (rare - mid)//2, n - mid - (rare - mid)//2
    while h >= 2:
        probs[h-2] = probs[h] * h*(h-1) / (4.0*(r_+1)*(c_+1)); h -= 2; r_ += 1; c_ += 1
    h, r_, c_ = mid, (rare - mid)//2, n - mid - (rare - mid)//2
    while h <= rare - 2:
        probs[h+2] = probs[h] * 4.0*r_*c_ / ((h+2.0)*(h+1.0)); h += 2; r_ -= 1; c_ -= 1
    probs /= probs.sum()
    return min(1.0, probs[probs <= probs[het]*(1 + 1e-9)].sum())

def hwe(label, AA, AB, BB):
    n = AA + AB + BB; q = (AB + 2*BB) / (2*n); p = 1 - q
    exp = np.array([p*p*n, 2*p*q*n, q*q*n]); obs = np.array([AA, AB, BB])
    x2 = ((obs - exp)**2 / exp).sum()
    return {'set': label, 'N': n, 'obs': f'{AA}/{AB}/{BB}', 'MAF': q,
            'exp': '/'.join(f'{e:.1f}' for e in exp), 'chi2': x2, 'chi2_p': chi2.sf(x2, 1),
            'exact_p': hwe_exact(AB, AA, BB)}
h = pd.DataFrame([
    hwe('CONTROL S2 rs11549465 subset', 64, 9, 0),
    hwe('CONTROL S2 rs41508050 subset', 49, 11, 0),
    hwe('rs11549465 full, ASSUMING 1=het, no hom', int((df.rs11549465==0).sum()), int((df.rs11549465==1).sum()), 0),
    hwe('rs41508050 full, ASSUMING 1=het, no hom', int((df.rs41508050==0).sum()), int((df.rs41508050==1).sum()), 0)])
print(); print(h.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
res.to_csv(OUT / 'genotype_mortality.csv', index=False); h.to_csv(OUT / 'hwe.csv', index=False)
print('Saved:', OUT / 'genotype_mortality.csv', '|', OUT / 'hwe.csv')

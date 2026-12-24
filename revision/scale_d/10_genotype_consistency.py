"""Consistency check raised in review of the Scale D summary:
correct allele labels, mortality vs composite outcome by genotype, MAF by denominator."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

OUT = Path('revision/scale_d/results')
df = pd.read_excel('/home/marko-b2/genetika_COVID19_v2.xlsx').dropna(subset=['godine']).reset_index(drop=True)
df['composite'] = ((df['HFV'] == 1) | (df['MV'] == 1) | (df['smrtni_ishod'] == 1)).astype(int)
LAB = {'rs11549465': ('CC', 'CT/TT', 'C>T'), 'rs41508050': ('GG', 'GA/AA', 'G>A')}

rows = []
for snp, (ref, car, alleles) in LAB.items():
    d = df[df[snp].notna()]
    print(f'\n=== {snp}  ({alleles})  genotyped {len(d)} of {len(df)}')
    print(pd.crosstab(d[snp].map({0: ref, 1: car}), [d['smrtni_ishod'], d['composite']],
                      rownames=['genotype'], colnames=['death', 'composite'], margins=True))
    for outcome in ['smrtni_ishod', 'composite']:
        c, r = d[d[snp] == 1], d[d[snp] == 0]
        t = np.array([[int(c[outcome].sum()), len(c) - int(c[outcome].sum())],
                      [int(r[outcome].sum()), len(r) - int(r[outcome].sum())]])
        o = odds_ratio(t, kind='conditional'); ci = o.confidence_interval(0.95)
        rows.append({'SNP': snp, 'alleles': alleles, 'outcome': outcome,
                     'carrier_label': car, 'carrier_events': t[0, 0], 'carrier_n': len(c),
                     'ref_label': ref, 'ref_events': t[1, 0], 'ref_n': len(r),
                     'OR': o.statistic, 'CI_low': ci.low, 'CI_high': ci.high,
                     'fisher_p': fisher_exact(t)[1]})
res = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print('\n=== association by outcome'); print(res.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

print('\n=== MAF by denominator (heterozygotes / 2N, assuming no rare homozygotes)')
maf = []
for snp in LAB:
    d = df[df[snp].notna()]; het = int((d[snp] == 1).sum())
    maf.append({'SNP': snp, 'set': 'analytic (genotyped)', 'N': len(d), 'het': het,
                'alleles_2N': 2*len(d), 'MAF': het / (2*len(d))})
for snp, n, het in [('rs11549465', 73, 9), ('rs41508050', 60, 11)]:
    maf.append({'SNP': snp, 'set': 'HWE subset (Table S2)', 'N': n, 'het': het,
                'alleles_2N': 2*n, 'MAF': het / (2*n)})
print(pd.DataFrame(maf).sort_values(['SNP', 'set']).to_string(index=False, float_format=lambda v: f'{v:.4f}'))

print('\n=== rs11549465: carrier deaths needed for significance, reference fixed at 26/78')
for x in range(0, 4):
    p = fisher_exact([[x, 11 - x], [26, 52]])[1]
    print(f'  {x} death(s) among 11 carriers: p = {p:.4f}{"   <== p < 0.05" if p < 0.05 else ""}')

res.to_csv(OUT / 'genotype_consistency.csv', index=False)
pd.DataFrame(maf).to_csv(OUT / 'maf_by_denominator.csv', index=False)
print('\nSaved:', OUT / 'genotype_consistency.csv', '|', OUT / 'maf_by_denominator.csv')

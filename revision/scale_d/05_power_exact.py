"""Exact power for Fisher's exact test by full enumeration of outcome tables.
No simulation: group sizes are fixed, so all (x,y) outcomes are enumerable."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, binom

OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05

def sig_matrix(n_car, n_ref, alpha=ALPHA):
    """Which (x,y) outcomes are significant. Depends only on counts, not on OR."""
    M = np.zeros((n_car+1, n_ref+1), dtype=bool)
    for x in range(n_car+1):
        for y in range(n_ref+1):
            M[x, y] = fisher_exact([[x, n_car-x], [y, n_ref-y]])[1] < alpha
    return M

def p_from_OR(p_ref, OR):
    o = OR * (p_ref / (1 - p_ref)); return o / (1 + o)

def power(M, n_car, n_ref, p_ref, OR):
    p_car = p_from_OR(p_ref, OR)
    px = binom.pmf(np.arange(n_car+1), n_car, p_car)
    py = binom.pmf(np.arange(n_ref+1), n_ref, p_ref)
    return float(px @ M @ py), p_car

SC = {
  'rs11549465 MANUSCRIPT baseline (28/78)': (11, 78, 28/78),
  'rs11549465 ACTUAL data (26/78)':         (11, 78, 26/78),
  'rs41508050 ACTUAL data (22/66)':         (11, 66, 22/66),
}
grid = np.round(np.arange(0.05, 1.001, 0.005), 3)
rows, curves = [], []
for name, (nc, nr, pr) in SC.items():
    M = sig_matrix(nc, nr)
    print(f'{name}: significance matrix {M.shape}, significant cells {M.sum()} of {M.size}')
    pw = np.array([power(M, nc, nr, pr, o)[0] for o in grid])
    curves.append(pd.DataFrame({'scenario': name, 'OR': grid, 'power': pw}))
    for o in [0.1, 0.2, 0.3, 0.45, 0.5]:
        p, pc = power(M, nc, nr, pr, o)
        rows.append({'scenario': name, 'n_carrier': nc, 'n_ref': nr, 'p_ref': pr,
                     'OR': o, 'p_carrier': pc, 'power': p})
    for tgt in [0.5, 0.8]:
        ok = grid[pw >= tgt]
        rows.append({'scenario': name, 'n_carrier': nc, 'n_ref': nr, 'p_ref': pr,
                     'OR': (ok.max() if len(ok) else np.nan), 'p_carrier': np.nan,
                     'power': tgt, 'note': f'max OR reaching {tgt:.0%} power'})
res = pd.DataFrame(rows)
pd.set_option('display.width', 220)
print(); print(res.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

# How many carrier deaths would have been needed for significance (observed margins)?
for name, (nc, nr, pr) in SC.items():
    obs_ref = int(round(pr * nr)); M = sig_matrix(nc, nr)
    sig_x = [x for x in range(nc+1) if M[x, obs_ref]]
    print(f'{name}: with {obs_ref}/{nr} reference deaths, p<0.05 only if carrier deaths in {sig_x}')

res.to_csv(OUT / 'power_exact.csv', index=False)
pd.concat(curves).to_csv(OUT / 'power_curves.csv', index=False)
print('Saved:', OUT / 'power_exact.csv', '|', OUT / 'power_curves.csv')

"""Where and by how much the second law is violated in the posterior; I today and its slope.
Input: results/second_law_chain.npz. Output: results/second_law_analysis.json, results/second_law_bands.json"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcmc import ZG, TOL, I_grid
from closure.paths import res, save

d = np.load(res('second_law_chain.npz')); ch, lp = d['chain'], d['logp']; chi = -2*lp
I = I_grid(ch)
dI = np.diff(I, axis=1); zmid = 0.5*(ZG[1:] + ZG[:-1])
low = dI[:, zmid < 2.0].max(axis=1) > TOL


def max_drop(row):
    """largest relative decrease of I in time (scanning from the past to today)."""
    best, mx = 0.0, row[-1]
    for v in row[::-1]:
        mx = max(mx, v); best = max(best, (mx - v)/mx)
    return best


drop = np.array([max_drop(r) for r in I[:, ZG <= 2.0]])
zv = zmid[zmid < 2.0][np.argmax(dI[:, zmid < 2.0], axis=1)][low]
slope0 = (I[:, 1] - I[:, 0])/(ZG[1] - ZG[0])
out = dict(fraction_monotone_z_le_2=float((~low).mean()),
           z_violation_quantiles_5_16_50_84_95=np.percentile(zv, [5, 16, 50, 84, 95]).tolist(),
           relative_drop_quantiles_50_84_95=np.percentile(drop, [50, 84, 95]).tolist(),
           fraction_drop_above_5pc=float((drop > 0.05).mean()),
           I0_16_50_84=np.percentile(I[:, 0], [16, 50, 84]).tolist(),
           dIdz0_16_50_84=np.percentile(slope0, [16, 50, 84]).tolist(),
           fraction_I_decreasing_today=float((slope0 > 0).mean()),
           plateau_I05_minus_I1_16_50_84=np.percentile(I[:, 50] - I[:, 100], [16, 50, 84]).tolist())
print(out)
save(out, 'second_law_analysis.json')
save(dict(z=ZG.tolist(), q=[2.5, 16, 50, 84, 97.5],
          bands=np.percentile(I, [2.5, 16, 50, 84, 97.5], axis=0).tolist()), 'second_law_bands.json')

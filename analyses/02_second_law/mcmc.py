"""Second law dI/dt >= 0 against DESI DR2 BAO + Pantheon+ + Planck CMB priors.
Model: free dark-energy density, 4 spline nodes (closure.trace.SplineDE); flat priors
h in (0.5, 0.9), omega_c in (0.06, 0.18), q_k in (0.01, 6). emcee, seed 1.
Usage: python analyses/02_second_law/mcmc.py [nwalkers=40] [nsteps=3000]
Output: results/second_law_chain.npz, results/second_law_summary.json"""
import sys
import numpy as np
import emcee
from closure import likelihood as like
from closure.trace import H_spline, saturation_spline
from closure.paths import res, save
from closure.constants import OB, OMR

NW = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
LNA = np.linspace(np.log(1e-8), 0, 6000)
ZG = np.linspace(0, 3.0, 301)
TOL = 1e-4


def chi2(theta):
    h, omc, q = theta[0], theta[1], theta[2:]
    H = H_spline(LNA, h, omc, q)
    if H is None or not np.all(np.isfinite(H)):
        return np.inf
    o = like.observables(LNA, H[:, None], OB, omc + OB)
    c = float(o['cmb'][0] + o['bao'][0] + o['sn'][0])
    return c if np.isfinite(c) else np.inf


def logp(theta):
    h, omc, q = theta[0], theta[1], theta[2:]
    if not (0.5 < h < 0.9 and 0.06 < omc < 0.18 and np.all((q > 0.01) & (q < 6))):
        return -np.inf
    return -0.5*chi2(theta)


def I_grid(samples):
    return np.array([saturation_spline(ZG, s[0], s[1], s[2:])[0] for s in samples])


def monotone(I, zmax=None):
    sel = slice(None) if zmax is None else (ZG <= zmax)
    return np.all(np.diff(I[:, sel], axis=1) <= TOL, axis=1)


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    p0 = np.column_stack([0.68 + 0.01*rng.standard_normal(NW), 0.12 + 0.002*rng.standard_normal(NW),
                          1 + 0.1*rng.standard_normal((NW, 4))])
    sampler = emcee.EnsembleSampler(NW, 6, logp)
    sampler.run_mcmc(p0, NS, progress=False)
    ch = sampler.get_chain(discard=NS//3, thin=10, flat=True)
    lp = sampler.get_log_prob(discard=NS//3, thin=10, flat=True)
    np.savez_compressed(res('second_law_chain.npz'), chain=ch, logp=lp)
    tau = sampler.get_autocorr_time(tol=0).tolist()
    I = I_grid(ch); chi = -2*lp
    m2, m3 = monotone(I, 2.0), monotone(I)
    # prior fraction of monotone histories (flat prior, physical region)
    pr = np.column_stack([rng.uniform(0.5, 0.9, 20000), rng.uniform(0.06, 0.18, 20000), rng.uniform(0.01, 6, (20000, 4))])
    pr = pr[pr[:, 0]**2 - pr[:, 1] - OB - OMR > 0][:6000]
    fprior = float(monotone(I_grid(pr), 2.0).mean())
    out = dict(n_samples=int(len(ch)), autocorr_steps=tau, chi2_min=float(chi.min()),
               chi2_min_monotone=float(chi[m2].min()), chi2_min_violating=float(chi[~m2].min()),
               fraction_monotone_z_le_2=float(m2.mean()), fraction_monotone_z_le_3=float(m3.mean()),
               fraction_prior_monotone_z_le_2=fprior,
               bestfit=ch[np.argmin(chi)].tolist(), median=np.median(ch, axis=0).tolist())
    print(out)
    save(out, 'second_law_summary.json')

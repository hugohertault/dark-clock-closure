"""Trace law of the conformal-entanglement equilibrium on the Hubble diamond (D = 4, ell = 1/H).

Equilibrium (paper I):  (D-2) S_ent = (2 pi ell V/(D+1)) (-T^mu_mu).
With S_ent = I A/(4G), ell = 1/H and Friedmann:  I = (rho - 3p)/(10 rho) = (1 - 3 w_tot)/10.
Dark clock (mimetic): rho = eps + V, p = -V, so -T = rho_b + eps + 4V and the closure reads
    V(t) = [10 I(t) rho_tot(t) - rho_b - eps] / 4 .
"""
import numpy as np
from scipy.interpolate import CubicSpline
from .constants import C, OMR, OB

ZNODES = np.array([0.0, 0.5, 1.0, 1.5, 2.5])
XNODES = -np.log1p(ZNODES)


def saturation(rho, p):
    """I = (rho - 3p)/(10 rho) for the Hubble diamond (radiation drops out: it is traceless)."""
    return (rho - 3*p)/(10*rho)


def mimetic_potential(I, rho_tot, rho_b, eps):
    """Closure of the dark clock by the trace law: the potential V fixed by the saturation I."""
    return (10*I*rho_tot - rho_b - eps)/4


def w0wa_components(z, h, omc, w0=-1.0, wa=0.0, ob=OB):
    """(rho_m, rho_r, rho_de, p_de) in units of H^2 * C^2 (i.e. omega_i a^-3(1+w))."""
    a = 1/(1 + np.asarray(z, float))
    ode = h**2 - omc - ob - OMR
    rde = ode*a**(-3*(1 + w0 + wa))*np.exp(-3*wa*(1 - a))
    return (omc + ob)*a**-3, OMR*a**-4, rde, (w0 + wa*(1 - a))*rde


def saturation_w0wa(z, h, omc, w0=-1.0, wa=0.0, ob=OB):
    rm, rr, rde, pde = w0wa_components(z, h, omc, w0, wa, ob)
    return saturation(rm + rr + rde, rr/3 + pde)


class SplineDE:
    """Free dark-energy density: ln(rho_DE/rho_DE0) is a cubic spline in ln a through 4 free nodes
    (z = 0.5, 1, 1.5, 2.5), natural at z = 0, zero slope at z = 2.5 (C1 match to a constant beyond).
    w_DE is therefore continuous, which is required to test a condition on dI/dt."""

    def __init__(self, q):
        self.v = np.concatenate([[0.0], np.log(np.asarray(q, float))])
        self.cs = CubicSpline(XNODES[::-1], self.v[::-1], bc_type=((1, 0.0), (2, 0.0)))

    def lnrho(self, x, nu=0):
        x = np.asarray(x, float)
        y = self.cs(np.maximum(x, XNODES[-1]), nu)
        return np.where(x < XNODES[-1], self.v[-1] if nu == 0 else 0.0, y)


def H_spline(lna, h, omc, q, ob=OB):
    """H(a) [1/Mpc] for the spline model, or None if unphysical."""
    ode = h**2 - omc - ob - OMR
    if ode <= 0 or np.any(np.asarray(q) <= 0):
        return None
    a = np.exp(lna)
    H2 = (omc + ob)*a**-3 + OMR*a**-4 + ode*np.exp(SplineDE(q).lnrho(lna))
    return np.sqrt(H2)/C


def saturation_spline(z, h, omc, q, ob=OB):
    """I(z) and w_tot(z) for the spline model (p_DE = -rho_DE - (1/3) d rho_DE/d ln a)."""
    z = np.asarray(z, float); x = -np.log1p(z)
    s = SplineDE(q); ode = h**2 - omc - ob - OMR
    rde = ode*np.exp(s.lnrho(x)); pde = -rde - rde*s.lnrho(x, 1)/3
    rm = (omc + ob)*(1 + z)**3; rr = OMR*(1 + z)**4
    rho = rm + rr + rde; p = rr/3 + pde
    return saturation(rho, p), p/rho

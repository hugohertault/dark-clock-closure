"""Cosmological constants. Units: Mpc, c = 1. H [1/Mpc] = h / C with C = c/(100 km/s) in Mpc.
Densities are written in units of H^2 (8 pi G/3 absorbed): H^2 = sum rho_i."""
C = 2997.92458            # c / (100 km/s/Mpc), in Mpc
TCMB = 2.7255             # K
NEFF = 3.044
OMG = 2.4728e-5*(TCMB/2.7255)**4   # omega_gamma
OMR = OMG*(1 + 0.2271*NEFF)        # omega_r (photons + massless neutrinos)
OB = 0.02236                       # omega_b (Planck 2018 prior)

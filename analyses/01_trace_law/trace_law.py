"""Saturation I(z) of the Hubble diamond required by the trace law, for the reference LCDM and w0wa fits,
and the dark-clock potential it implies. Output: results/trace_law.json"""
import numpy as np
from closure.trace import saturation_w0wa, w0wa_components
from closure.paths import save

LCDM = (0.6831124964438888, 0.11967861076811989)
W0WA = (0.6775968870631137, 0.12083180119903025, -0.8494187617018063, -0.5605768492264185)
z = np.array([1100, 100, 10, 3, 2, 1.5, 1, 0.79, 0.5, 0.3, 0.2, 0.1, 0.0, -0.3, -0.5, -0.7, -0.9])
I_l = saturation_w0wa(z, *LCDM)
I_w = saturation_w0wa(z, *W0WA)
zf = np.linspace(3, -0.95, 8000)
Iw = saturation_w0wa(zf, *W0WA); Il = saturation_w0wa(zf, *LCDM)
peak = float(zf[np.argmax(Iw)])
# monotonicity in time (z decreasing): dI <= 0 along increasing z
mono_l = bool(np.all(np.diff(Il[::-1]) <= 1e-12))
mono_w_past = bool(np.all(np.diff(saturation_w0wa(np.linspace(3, 0, 4000), *W0WA)) >= -1e-12))
out = dict(z=z.tolist(), I_LCDM=I_l.tolist(), I_w0wa=I_w.tolist(), z_peak_I_w0wa=peak,
           LCDM_monotone=mono_l, w0wa_monotone_for_z_ge_0=mono_w_past,
           I_de_Sitter=0.4, I_matter=0.1, I_radiation=0.0)
for zi, a, b in zip(z, I_l, I_w):
    print(f'z = {zi:7.2f}   I_LCDM = {a:.4f}   I_w0wa = {b:.4f}')
print('w0wa: maximum of I at z =', round(peak, 3), '; LCDM monotone:', mono_l, '; w0wa monotone for z >= 0:', mono_w_past)
save(out, 'trace_law.json')

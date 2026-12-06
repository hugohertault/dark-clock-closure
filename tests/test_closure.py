"""Regression tests.  pytest -q tests/   (the likelihood test needs data/fetch_data.py)"""
import os, subprocess, sys
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from closure.constants import OB
from closure.trace import saturation_w0wa, saturation_spline, H_spline

HAVE_DATA = os.path.exists(os.path.join(ROOT, 'data', 'pp.cov'))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason='run data/fetch_data.py')
LNA = np.linspace(np.log(1e-8), 0, 6000)
LCDM = (0.6831124964438888, 0.11967861076811989)
W0WA = (0.6775968870631137, 0.12083180119903025, -0.8494187617018063, -0.5605768492264185)


def test_derivation():
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'derivations', 'd01_closure.py')], capture_output=True, text=True)
    assert out.returncode == 0 and 'd01 OK' in out.stdout


def test_saturation_limits():
    assert abs(saturation_w0wa(10.0, *LCDM) - 0.1) < 2e-3          # matter era
    assert abs(saturation_w0wa(0.0, *LCDM) - 0.3086) < 1e-3       # today
    assert saturation_w0wa(-0.99, *LCDM) < 0.4 + 1e-6              # de Sitter limit


def test_spline_reduces_to_lcdm():
    z = np.linspace(0, 3, 50)
    I, _ = saturation_spline(z, *LCDM, [1, 1, 1, 1])
    assert np.allclose(I, saturation_w0wa(z, *LCDM), atol=1e-10)


@needs_data
def test_reference_chi2():
    from closure import likelihood as like
    h, omc = LCDM
    o = like.observables(LNA, like.H_w0wa(LNA, h, omc, OB)[:, None], OB, omc + OB)
    assert abs(float(o['cmb'][0] + o['bao'][0] + o['sn'][0]) - 1422.03) < 0.02
    o = like.observables(LNA, H_spline(LNA, h, omc, [1, 1, 1, 1])[:, None], OB, omc + OB)
    assert abs(float(o['cmb'][0] + o['bao'][0] + o['sn'][0]) - 1422.03) < 0.02

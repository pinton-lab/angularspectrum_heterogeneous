"""Tests for asm_lean: nonlinear step, loss budget, bowl source, two stages."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from scipy.special import jv

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from asm_lean import (  # noqa: E402
    Grid, Layer, MarchConfig, BowlSource, SpectralFilter, march,
    resample_field, design_two_stage, run_two_stage, skull_gain_db,
    smooth_axial, forward_velocity,
)

F0, C0, RHO, BETA, P0 = 1e6, 1500.0, 1000.0, 3.5, 1e6
N = BETA / (2 * RHO * C0 ** 3)
SHOCK_Z = 1.0 / (2 * N * 2 * np.pi * F0 * P0)       # sigma = 1


def _plane(ppp=64, ncyc=4):
    g = Grid(2, 2, ppp * ncyc, 1e-3, 1e-3, 1 / (F0 * ppp))
    p = P0 * np.sin(2 * np.pi * F0 * g.tau)
    return g, np.broadcast_to(p, (2, 2, g.nT)).astype(np.float32)


def _cfg(**kw):
    base = dict(f0=F0, layers=[Layer(0.0, C0, RHO, BETA, 0.0)],
                dz_max=SHOCK_Z / 200, nonlinear_obliquity='none',
                lateral_lowpass=0.0)
    base.update(kw)
    return MarchConfig(**base)


def _harm(w, n, ppp=64):
    return abs(np.fft.rfft(w)[n * len(w) // ppp]) / (len(w) / 2) / P0


def test_fubini_harmonics():
    g, p = _plane()
    r = march(p, g, _cfg(), 0.0, 0.9 * SHOCK_Z)
    w = r['waveform'][:, -1]
    for n in (1, 2, 3):
        exact = 2 * jv(n, n * 0.9) / (n * 0.9)
        assert _harm(w, n) == pytest.approx(exact, rel=0.01)
    # no shock yet: the nonlinear step removes almost no energy
    assert r["L_shock"].sum() < 5e-3 * r["E_start"]   # numerical, 0.3 % at 64 ppp


def test_sawtooth_energy_and_closure():
    g, p = _plane()
    sigma = 4.0
    r = march(p, g, _cfg(dz_max=SHOCK_Z / 100), 0.0, sigma * SHOCK_Z)
    # exact weak-shock solution V = sin(psi), phase = psi - sigma sin(psi),
    # from the shock (psi_s = sigma sin(psi_s)) to pi; mean square over a period
    from scipy.optimize import brentq
    psi_s = brentq(lambda q: q - sigma * np.sin(q), 1e-3, np.pi)
    psi = np.linspace(psi_s, np.pi, 20001)
    ms = np.trapezoid(np.sin(psi) ** 2 * (1 - sigma * np.cos(psi)), psi) / np.pi
    exact = ms / 0.5
    err64 = r['E_plane'][-1] / r['E_start'] / exact - 1
    # A captured shock is about one sample wide, so sum p^2 is low by about
    # (jump)^2 dT per shock. The deficit is first order in dT: 4.9 % at
    # 64 points per period and 2.5 % at 128.
    assert -0.06 < err64 < 0
    g2, p2 = _plane(ppp=128)
    r2 = march(p2, g2, _cfg(dz_max=SHOCK_Z / 100), 0.0, sigma * SHOCK_Z)
    err128 = r2['E_plane'][-1] / r2['E_start'] / exact - 1
    assert abs(err128) < 0.6 * abs(err64)
    assert r['L_abs'].sum() == 0
    assert r['L_shock'].sum() == pytest.approx(r['E_start'] - r['E_plane'][-1], rel=1e-3)
    assert abs(r['closure']) < 1e-3
    # heat map integrates to the lost fluence
    lost = (r['Q_shock_xz'][0] * r['dz']).sum()
    f_in = (p[0, 0] ** 2).sum() * g.dT / (RHO * C0)
    assert lost == pytest.approx(f_in - r['fluence_xz'][0, -1], rel=2e-3)


def test_linear_absorption_and_heat():
    g, p = _plane()
    a0 = 0.6
    cfg = _cfg(layers=[Layer(0.0, C0, RHO, BETA, a0, 1.0)], nonlinear=False,
               dz_max=1e-4)
    L = 20e-3
    r = march(p, g, cfg, 0.0, L)
    amp = np.abs(r['waveform'][:, -1]).max() / P0
    assert amp == pytest.approx(10 ** (-a0 * (L * 100) * (F0 / 1e6) / 20), rel=2e-3)
    assert r['L_shock'].sum() == 0
    assert abs(r['closure']) < 1e-3
    f_in = (p[0, 0] ** 2).sum() * g.dT / (RHO * C0)
    assert (r['Q_abs_xz'][0] * r['dz']).sum() == pytest.approx(
        f_in - r['fluence_xz'][0, -1], rel=5e-3)


def test_layers_and_filter():
    g, p = _plane()
    layers = [Layer(0.0, 1500.0, 1000.0, 3.5, 0.0),
              Layer(5e-3, 1540.0, 1040.0, 4.3, 0.6, 1.0)]
    filt = SpectralFilter(5e-3, skull_gain_db(1.9 + 1.29 * 1.0, 1.29, F0))
    cfg = _cfg(layers=layers, nonlinear=False, dz_max=2e-4, filters=[filt],
               interface_transmission=False)
    r = march(p, g, cfg, 0.0, 10e-3)
    i = np.searchsorted(r['z'], 5e-3 - 1e-9)
    assert r['z'][i] == pytest.approx(5e-3)                 # step lands on the plane
    drop_db = -20 * np.log10(np.abs(r['waveform'][:, i]).max() / P0)
    assert drop_db == pytest.approx(1.9 + 1.29, abs=0.02)
    assert r['L_filter'].sum() > 0
    tail_db = -20 * np.log10(np.abs(r['waveform'][:, -1]).max()
                             / np.abs(r['waveform'][:, i]).max())
    assert tail_db == pytest.approx(0.6 * 0.5, abs=0.02)    # 5 mm of brain at 1 MHz


def _small_bowl():
    roc, fnum = 12e-3, 1.5
    layers = [Layer(0.0, C0, RHO, BETA, 0.0)]
    return design_two_stage(F0, roc, fnum, layers, handoff_before_focus=4e-3,
                            end_after_focus=2e-3, harmonics1=2, harmonics2=4,
                            ppp1=16, ppp2=16, n_flat=4, margin_wavelengths=2.0,
                            dz_wavelengths=0.25)


@pytest.fixture(scope='module')
def bowl_runs():
    d = _small_bowl()
    r1, r2, hand = run_two_stage(d, 1.0, nonlinear=False)
    # single-stage reference on the coarse grid through the focus
    src = d.source
    ref = march(None, d.grid1, MarchConfig(**{**d.cfg1.__dict__, 'nonlinear': False}),
                0.0, d.z_end, source=src)
    return d, r1, r2, ref


def test_bowl_linear_focal_gain(bowl_runs):
    d, r1, r2, ref = bowl_runs
    k = 2 * np.pi * F0 / C0
    h = d.source.depth
    # O'Neil: |p| at the geometric focus of a uniformly driven bowl = p0 k h
    # (CW value; the 4-cycle burst reaches it at the centre of the pulse)
    i = np.argmin(np.abs(ref['z'] - d.source.roc))
    amp = np.abs(ref['waveform'][:, i]).max()
    assert amp == pytest.approx(k * h, rel=0.05)
    assert abs(ref['closure']) < 2e-2


def test_two_stage_matches_single_stage(bowl_runs):
    d, r1, r2, ref = bowl_runs
    i2 = np.argmin(np.abs(r2['z'] - d.source.roc))
    ir = np.argmin(np.abs(ref['z'] - d.source.roc))
    a2 = np.abs(r2['waveform'][:, i2]).max()
    ar = np.abs(ref['waveform'][:, ir]).max()
    assert a2 == pytest.approx(ar, rel=0.03)


def test_resample_preserves_bandlimited_field():
    g1 = Grid(32, 32, 64, 1e-3, 1e-3, 1e-7)
    x, t = g1.x, g1.tau
    f = (np.exp(-(x[:, None, None] / 3e-3) ** 2 - (x[None, :, None] / 3e-3) ** 2)
         * np.exp(-(t / 8e-7) ** 2) * np.sin(2 * np.pi * 1e6 * t))[...].astype(np.float32)
    g2 = Grid(48, 48, 96, 0.5e-3, 0.5e-3, 0.5e-7)
    out = resample_field(f, g1, g2, edge_taper=0.05)
    assert out.shape == (48, 48, 96)
    x2, t2 = g2.x, g2.tau
    exact = (np.exp(-(x2[:, None, None] / 3e-3) ** 2 - (x2[None, :, None] / 3e-3) ** 2)
             * np.exp(-(t2 / 8e-7) ** 2) * np.sin(2 * np.pi * 1e6 * t2))
    c = slice(12, 36)
    assert np.abs(out[c, c, 24:72] - exact[c, c, 24:72]).max() < 0.02


def test_smooth_axial_conserves_integral():
    z = np.cumsum(np.random.default_rng(0).uniform(0.5, 1.5, 200)) * 1e-5
    H = 1 + 0.3 * np.sin(2 * np.pi * z / 1e-4)
    Hs = smooth_axial(H[None, :], z, 2e-4)[0]
    dz = np.diff(np.concatenate([[2 * z[0] - z[1]], z]))
    assert (Hs * dz).sum() == pytest.approx((H * dz).sum(), rel=0.02)
    assert Hs[20:-20].std() < 0.2 * H.std()


def test_forward_velocity_plane_wave():
    g, p = _plane()
    v = forward_velocity(p, g, C0, RHO)
    assert np.allclose(v, p / (RHO * C0), rtol=1e-4, atol=1e-4 * P0 / (RHO * C0))


# ---------------------------------------------------------------------------
# Quarter symmetry, maps, extrapolation, interface, angle filter, sweep
# ---------------------------------------------------------------------------
from asm_lean import (  # noqa: E402
    extrapolate_dt, refine_time, run_amplitude_sweep, unfold_quarter,
)


def _exact_sawtooth_ms(sigma):
    from scipy.optimize import brentq
    if sigma <= 1:
        return 0.5
    psi_s = brentq(lambda q: q - sigma * np.sin(q), 1e-3, np.pi)
    psi = np.linspace(psi_s, np.pi, 20001)
    return np.trapezoid(np.sin(psi) ** 2 * (1 - sigma * np.cos(psi)), psi) / np.pi


def test_quarter_plane_wave_fubini():
    g, p = _plane()
    gq = Grid(2, 2, g.nT, g.dX, g.dY, g.dT, quarter=True)
    r = march(p, gq, _cfg(), 0.0, 0.9 * SHOCK_Z)
    w = r['waveform'][:, -1]
    assert _harm(w, 2) == pytest.approx(2 * jv(2, 1.8) / 1.8, rel=0.01)
    # losses are 0.3 % of the energy here, so compare the residual to the energy
    assert abs(r['closure_abs']) < 1e-4 * r['E_start']


def test_maps_conserve_heat_and_extrapolation():
    sigma = 4.0
    out = {}
    for ppp in (64, 128):
        g, p = _plane(ppp=ppp)
        out[ppp] = march(p, g, _cfg(dz_max=SHOCK_Z / 100), 0.0, sigma * SHOCK_Z,
                         map_dz=sigma * SHOCK_Z / 20)
    r = out[64]
    m = r['maps']
    width = np.diff(m['z_edges'])
    assert m['Q_shock'].shape == (2, 2, 20)
    # bins hold the same heat as the per-step row output
    assert (m['Q_shock'][0, 0] * width).sum() == pytest.approx(
        (r['Q_shock_xz'][0] * r['dz']).sum(), rel=1e-4)
    f_in = (P0 ** 2 / 2) * (4 / F0) / (RHO * C0)            # 4 periods of a sine
    exact = f_in * (1 - _exact_sawtooth_ms(sigma) / 0.5)
    h64 = (m['Q_shock'][0, 0] * width).sum()
    qx = extrapolate_dt(m, out[128]['maps'])
    hx = (qx['Q_shock'][0, 0] * width).sum()
    assert abs(h64 / exact - 1) > 0.012          # first-order error at 64 points
    assert hx == pytest.approx(exact, rel=0.005)


def test_interface_transmission_budget():
    g, p = _plane()
    L1, L2 = Layer(0.0, 1500.0, 1000.0, 3.5, 0.0), Layer(2e-3, 1540.0, 1040.0, 4.3, 0.0)
    cfg = _cfg(layers=[L1, L2], nonlinear=False, dz_max=2e-4)
    r = march(p, g, cfg, 0.0, 4e-3)
    Z1, Z2 = 1500.0 * 1000.0, 1540.0 * 1040.0
    assert np.abs(r['waveform'][:, -1]).max() / P0 == pytest.approx(
        2 * Z2 / (Z1 + Z2), rel=1e-3)
    assert r['L_interface'].sum() == pytest.approx(
        r['E_start'] * (1 - 4 * Z1 * Z2 / (Z1 + Z2) ** 2), rel=2e-2)
    assert abs(r['closure']) < 1e-3


def test_angle_dependent_filter():
    ppp, nX = 32, 16
    g = Grid(nX, 2, ppp * 4, 0.5e-3, 0.5e-3, 1 / (F0 * ppp))
    k = 2 * np.pi * F0 / C0

    def tilted(m):
        kx = 2 * np.pi * m / (nX * g.dX)
        ph = 2 * np.pi * F0 * g.tau[None, None, :] + kx * g.x[:, None, None]
        return np.broadcast_to(P0 * np.sin(ph), (nX, 2, g.nT)).astype(np.float32), kx / k

    def gain(f, s):                       # pass below sin(theta) = 0.3
        return np.where(s[:, None] < 0.3, 1.0, 0.25) * np.ones((len(s), len(f)))

    for m, expect in ((0, 1.0), (2, 0.25)):
        p, s = tilted(m)
        assert (s < 0.3) == (expect == 1.0)
        cfg = _cfg(nonlinear=False, dz_max=1e-4,
                   filters=[SpectralFilter(1e-4, gain, angle=True)])
        r = march(p, g, cfg, 0.0, 2e-4)
        assert np.abs(r['field']).max() / P0 == pytest.approx(expect, rel=0.02)


@pytest.mark.parametrize('fnum,tol', [(1.0, 0.02), (0.7, 0.02)])
def test_bowl_focal_gain_wide_aperture(fnum, tol):
    roc = 10e-3
    d = design_two_stage(F0, roc, fnum, [Layer(0.0, C0, RHO, BETA, 0.0)],
                         handoff_before_focus=3e-3, end_after_focus=1e-3,
                         harmonics1=4, harmonics2=4, ppp1=16, ppp2=16, n_flat=6,
                         margin_wavelengths=3.0, dz_wavelengths=0.25, quarter=True)
    cfg = MarchConfig(**{**d.cfg1.__dict__, 'nonlinear': False})
    r = march(None, d.grid1, cfg, 0.0, roc + 1e-3, source=d.source)
    i = np.argmin(np.abs(r['z'] - roc))
    k, h = 2 * np.pi * F0 / C0, d.source.depth
    assert np.abs(r['waveform'][:, i]).max() == pytest.approx(k * h, rel=tol)
    # power-weighted <k/kz> of a uniformly driven bowl grows with aperture
    lo, hi = (1.06, 1.10) if fnum == 1.0 else (1.17, 1.23)   # 1.08 and 1.20
    assert lo < r['obliquity'][i] < hi


def test_quarter_matches_full_bowl(bowl_runs):
    d, r1, r2, ref = bowl_runs
    dq = design_two_stage(F0, 12e-3, 1.5, [Layer(0.0, C0, RHO, BETA, 0.0)],
                          handoff_before_focus=4e-3, end_after_focus=2e-3,
                          harmonics1=2, harmonics2=4, ppp1=16, ppp2=16, n_flat=4,
                          margin_wavelengths=2.0, dz_wavelengths=0.25, quarter=True)
    assert dq.grid1.n_samples * 4 == d.grid1.n_samples
    q1, q2, hand = run_two_stage(dq, 1.0, nonlinear=False)
    i2 = np.argmin(np.abs(r2['z'] - d.source.roc))
    iq = np.argmin(np.abs(q2['z'] - d.source.roc))
    assert np.abs(q2['waveform'][:, iq]).max() == pytest.approx(
        np.abs(r2['waveform'][:, i2]).max(), rel=0.03)
    assert q1['E_source'].sum() == pytest.approx(r1['E_source'].sum(), rel=0.02)
    assert q1['handoff_energy']['lost_fraction'] < 0.05
    assert r1['handoff_energy']['lost_fraction'] < 0.05
    assert unfold_quarter(hand).shape == (2 * dq.grid2.nX, 2 * dq.grid2.nY, dq.grid2.nT)


def test_sweep_writes_runs_and_extrapolates(tmp_path):
    d = design_two_stage(F0, 10e-3, 1.5, [Layer(0.0, C0, RHO, BETA, 0.3)],
                         handoff_before_focus=3e-3, end_after_focus=2e-3,
                         harmonics1=2, harmonics2=2, ppp1=16, ppp2=16, n_flat=4,
                         margin_wavelengths=2.0, dz_wavelengths=0.25, quarter=True)
    s = run_amplitude_sweep(d, [2e6, 8e6], map_dz=0.5e-3, richardson=True,
                            out_dir=str(tmp_path))
    assert len(s['runs']) == 2
    for run in s['runs']:
        f = np.load(run['path'])
        assert f['stage2__maps__Q_abs'].shape[2] == 10
        assert f['Qx__Q'].shape == f['stage2__maps__Q_abs'].shape
        assert f['fine__tau'].size == 2 * f['stage2__tau'].size
        assert abs(run['closure2']) < 2e-2
        assert 'stage2' not in run                      # dropped from memory
    # higher drive: more than linear growth of the peak positive pressure
    assert s['runs'][1]['p_pos_max'] > 4 * s['runs'][0]['p_pos_max'] * 0.98

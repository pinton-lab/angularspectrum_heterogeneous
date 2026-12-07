"""Memory-lean nonlinear angular spectrum march for focused heating studies.

This module is independent of ``angular_spectrum_solver.py`` and leaves it
untouched. It targets shock-enhanced focal heating of strongly focused
bowls, where the stored operators of the main solver do not fit on one
GPU. Differences from the main solver:

* No stored 3-D operators. The diffraction, absorption and filter
  multipliers are evaluated inside the jitted step from 1-D vectors, on the
  exact FFT wavenumber grid and the rfft (half) temporal spectrum.
* Layered medium along z (c, rho, beta, alpha0, y per layer), thin spectral
  filters at given planes (a skull), and a bowl source injected from its
  curved surface without storing one field per slice.
* The nonlinear step is sub-cycled locally, so a strong focus does not
  restart the march. Strang order is NL(dz/2) L(dz) NL(dz/2).
* The absorbing layers scale with dz.
* Loss budget. Each step returns the energy removed by absorption, by the
  nonlinear (shock-capturing) step, by the lateral low-pass filter, by
  evanescent decay, by the boundary layers and by spectral filters, with a
  closure residual.

Equation solved, in retarded time tau = t - z / c of the local layer:

    dp/dz = L p + N d(p^2)/dtau,     N = beta / (2 rho c^3)

Sign convention: numpy rfft, so a forward wave is exp(i (omega t - kz z))
and the retarded-frame propagator is exp(i dz (k - kz)).

Energy and heat
---------------
The fluence is F = sum_t p^2 dT / (rho c)  [J/m^2]. The scheme conserves
sum p^2 in the diffraction step, and the budget closes on that quantity.
The local heat is NOT simply -dF/dz when waves are oblique. A plane wave
at angle theta deposits q = 2 alpha I per unit volume, while its sum p^2
falls along z at 2 alpha I / cos(theta). The heat maps therefore are

    Q_abs   = sum_f 2 alpha(f) |P(x, y, f)|^2 / (rho c)   (no obliquity factor)
    Q_shock = (nonlinear-step loss per dz) / <k/kz>

and the budget entries (``L_*``) are the raw losses of sum p^2. With all
obliquity options off the two coincide.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _dc_field, replace as _replace
from functools import partial
from typing import Callable, Optional, Sequence

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.fft as jsf
import scipy.fft as sfft
from jax import jit, lax

NP_PER_DB = np.log(10.0) / 20.0


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------
@dataclass
class Grid:
    """Uniform (x, y, tau) grid. x = 0 and tau = 0 are at index n // 2.

    With ``quarter=True`` the field is even in x and in y and only the
    quadrant x > 0, y > 0 is stored, at x = (i + 1/2) dX. The beam axis
    then lies half a sample outside index 0. On-axis outputs (p_pos, p_neg,
    waveform) are extrapolated to the axis from samples [0, 0] and [1, 1].
    The "central row" outputs are the row y = dY/2. Lateral transforms are
    cosine transforms.
    """
    nX: int
    nY: int
    nT: int
    dX: float
    dY: float
    dT: float
    quarter: bool = False

    @property
    def x(self):
        if self.quarter:
            return (np.arange(self.nX) + 0.5) * self.dX
        return (np.arange(self.nX) - self.nX // 2) * self.dX

    @property
    def y(self):
        if self.quarter:
            return (np.arange(self.nY) + 0.5) * self.dY
        return (np.arange(self.nY) - self.nY // 2) * self.dY

    def k2_axes(self):
        """Squared lateral wavenumbers of the transform in use."""
        if self.quarter:
            return ((np.pi * np.arange(self.nX) / (self.nX * self.dX)) ** 2,
                    (np.pi * np.arange(self.nY) / (self.nY * self.dY)) ** 2)
        return ((2 * np.pi * np.fft.fftfreq(self.nX, self.dX)) ** 2,
                (2 * np.pi * np.fft.fftfreq(self.nY, self.dY)) ** 2)

    @property
    def tau(self):
        return (np.arange(self.nT) - self.nT // 2) * self.dT

    @property
    def n_samples(self):
        return self.nX * self.nY * self.nT


@dataclass
class Layer:
    """Homogeneous slab starting at z_start (m, same origin as the march).

    alpha0 is in dB/cm/MHz^y (0 for a lossless layer).
    """
    z_start: float
    c: float = 1500.0
    rho: float = 1000.0
    beta: float = 3.5
    alpha0: float = 0.0
    y: float = 1.0


@dataclass
class SpectralFilter:
    """Thin amplitude filter applied once when the march crosses z.

    gain : array (nF,) of amplitude transmission on the rfft frequency axis,
        or a callable gain(f_Hz) -> array, or a callable
        gain(f_Hz, sin_theta) -> array (n_sin, nF) when ``angle`` is True
        (sin_theta = k_perp / k of each plane-wave component).
    """
    z: float
    gain: object
    angle: bool = False
    n_sin: int = 65


def skull_gain_db(L0_db: float, slope_db_per_mhz: float, f_ref: float):
    """gain(f) = 10^(-(L0 + slope (f - f_ref)) / 20), flat below f_ref.

    For the coherent rat-skull law 1.9 + 1.29 f dB (f in MHz) use
    L0_db = 1.9 + 1.29 * f0_MHz, slope 1.29, f_ref = f0.
    """
    def gain(f):
        fm = np.asarray(f) / 1e6
        return 10.0 ** (-(L0_db + slope_db_per_mhz
                          * np.maximum(fm - f_ref / 1e6, 0.0)) / 20.0)
    return gain


@dataclass
class BowlSource:
    """Spherical bowl with its apex at z = 0, radiating toward +z.

    The surface is injected plane by plane as the march passes each depth.
    p0 is the surface pressure rho c v_n of a uniformly driven bowl when
    ``apodization='oneil'`` (the projected pressure is weighted by
    1 / cos^2 of the surface angle, which makes the plane injection radiate
    like a uniform normal velocity; the linear focal pressure is then
    p0 k h, h the bowl depth). ``apodization='uniform'`` adds p0 per
    projected pixel, as the legacy make_bowl_source_planes does.
    """
    roc: float
    radius: float
    f0: float
    p0: float = 1.0
    n_flat: float = 8.0          # cycles at full amplitude
    n_ramp: float = 1.5          # cycles in each cosine ramp
    apodization: str = 'oneil'
    inner_radius: float = 0.0

    @property
    def depth(self):
        return self.roc - np.sqrt(self.roc ** 2 - self.radius ** 2)

    @property
    def half_angle(self):
        return np.arcsin(self.radius / self.roc)

    @property
    def burst_duration(self):
        return (self.n_flat + 2 * self.n_ramp) / self.f0


@dataclass
class MarchConfig:
    f0: float
    layers: Sequence[Layer]
    dz_max: float
    nonlinear: bool = True
    cfl: float = 0.4                 # CFL of each nonlinear sub-step
    split_cfl: float = 2.0           # max 2 N p dz / dT per full step
    absorption_obliquity: bool = True
    nonlinear_obliquity: str = 'scalar'   # 'none' | 'scalar' | 'mode'
    obliquity_cap: float = 4.0
    lateral_lowpass: float = 0.9     # fraction of the lateral Nyquist; 0 = off
    boundary_width: float = 0.0      # lateral absorbing layer (m); 0 = off
    time_taper: float = 0.0          # absorbing layer at both ends of tau (s)
    boundary_strength: float = 4.0   # Np per wavelength at the outer edge
    filters: Sequence[SpectralFilter] = ()
    interface_transmission: bool = True
    verbose: bool = False


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
def _mc(dm, dp):
    """Monotonized-central limited slope."""
    same = (dm * dp) > 0
    mag = jnp.minimum(jnp.minimum(2 * jnp.abs(dm), 2 * jnp.abs(dp)),
                      0.5 * jnp.abs(dm + dp))
    return jnp.where(same, jnp.sign(dm) * mag, 0.0)


def _nl_rhs(p):
    """d(p^2)/dtau, second order (MUSCL-MC states, local Lax-Friedrichs).

    Conservation form p_z + N d(f)/dtau = 0 with f = -p^2, characteristic
    speed f' = -2 p. The time axis is treated as periodic. The time taper
    keeps both ends at zero for bursts.
    """
    dm = p - jnp.roll(p, 1, axis=2)
    dp = jnp.roll(p, -1, axis=2) - p
    s = _mc(dm, dp)
    uL = p + 0.5 * s                         # left state at j + 1/2
    uR = jnp.roll(p - 0.5 * s, -1, axis=2)   # right state at j + 1/2
    a = 2.0 * jnp.maximum(jnp.abs(uL), jnp.abs(uR))
    F = -0.5 * (uL * uL + uR * uR) - 0.5 * a * (uR - uL)
    return -(F - jnp.roll(F, 1, axis=2))


@jit
def _nl_advance(p, c_step, n_sub):
    """n_sub Heun sub-steps of dp/dz = N d(p^2)/dtau, c_step = N dz_sub / dT.

    Returns the field and the per-pixel loss of sum_t p^2.
    """
    def body(_, q):
        q1 = q + c_step * _nl_rhs(q)
        return 0.5 * q + 0.5 * (q1 + c_step * _nl_rhs(q1))
    q = lax.fori_loop(0, n_sub, body, p)
    loss = jnp.sum((p - q) * (p + q), axis=2)
    return q, loss


def _dct2c(P, inverse=False):
    """Orthonormal DCT-II over (x, y) of a complex array (jax drops the
    imaginary part of complex input, so the two parts go separately)."""
    f = jsf.idctn if inverse else jsf.dctn
    re = f(P.real, type=2, axes=(0, 1), norm='ortho')
    im = f(P.imag, type=2, axes=(0, 1), norm='ortho')
    return (re + 1j * im).astype(P.dtype)


def _fwd_xy(P, quarter):
    return _dct2c(P) if quarter else jnp.fft.fft2(P, axes=(0, 1))


def _inv_xy(P, quarter):
    return _dct2c(P, inverse=True) if quarter else jnp.fft.ifft2(P, axes=(0, 1))


def _spectral_grids(P_shape, kx2, ky2, kf):
    kk = kx2[:, None, None] + ky2[None, :, None]
    k = kf[None, None, :]
    arg = k * k - kk
    prop = arg > 0
    kz = jnp.sqrt(jnp.abs(arg))
    return kk, k, prop, kz


@partial(jit, static_argnames=('abs_obl', 'want_map', 'quarter', 'lp_map'))
def _linear_step(p, dz, kx2, ky2, kf, wf, alpha, alpha_star, lp_k2, obl_cap,
                 abs_obl=True, want_map=True, quarter=False, lp_map=False):
    """Diffraction, lateral low-pass and absorption over dz.

    Returns p, the absorption heat map 'sum_f (e^{2 alpha dz} - 1) |P|^2'
    in sum-p^2 units, the power-weighted <k/kz>, and the losses of
    sum p^2 over the plane (evanescent, low-pass, absorption).
    """
    nX, nY, nT = p.shape
    norm_t = 1.0 / nT
    norm = norm_t if quarter else norm_t / (nX * nY)   # the DCT is orthonormal
    P = _fwd_xy(jnp.fft.rfft(p, axis=2), quarter)
    kk, k, prop, kz = _spectral_grids(P.shape, kx2, ky2, kf)
    w = wf[None, None, :]
    W = w * (P.real ** 2 + P.imag ** 2)

    # diffraction: unit modulus for propagating modes, decay for evanescent
    decay = jnp.where(prop, 1.0, jnp.exp(-dz * kz))
    phase = dz * jnp.where(prop, k - kz, k)
    e_evan = jnp.sum(W * (1.0 - decay * decay)) * norm
    W = W * decay * decay

    lp = (kk < lp_k2).astype(p.dtype)
    e_lp = jnp.sum(W * (1.0 - lp)) * norm
    W = W * lp
    if lp_map:
        # energy of the removed components, mapped where they are. It is
        # non-negative and sums to e_lp (the removed and kept parts are
        # orthogonal over the plane).
        R = _inv_xy(P * (decay * (1.0 - lp)).astype(P.dtype), quarter)
        q_lp = jnp.sum(w * (R.real ** 2 + R.imag ** 2), axis=2) * norm_t
    else:
        q_lp = jnp.zeros((nX, nY), p.dtype)

    obl = jnp.where(prop, jnp.minimum(k / jnp.maximum(kz, 1e-6 * k + 1e-30),
                                      obl_cap), 1.0)
    Wp = W * prop
    obl_mean = jnp.sum(Wp * obl) / (jnp.sum(Wp) + 1e-30)

    a = alpha[None, None, :] * dz
    a_star = alpha_star[None, None, :] * dz
    if abs_obl:
        a = a * obl
        a_star = a_star * obl
    e_abs = jnp.sum(W * (1.0 - jnp.exp(-2.0 * a))) * norm

    mult = (decay * lp * jnp.exp(-a)) * jnp.exp(1j * (phase - a_star))
    P = _inv_xy(P * mult.astype(P.dtype), quarter)
    if want_map:
        g = jnp.expm1(2.0 * alpha * dz)[None, None, :] * w
        q_abs = jnp.sum(g * (P.real ** 2 + P.imag ** 2), axis=2) * norm_t
    else:
        q_abs = jnp.zeros((nX, nY), p.dtype)
    p = jnp.fft.irfft(P, n=nT, axis=2).astype(p.dtype)
    return p, q_abs, q_lp, obl_mean, e_evan, e_lp, e_abs


@partial(jit, static_argnames=('quarter',))
def _obliquity_scale(dp, kx2, ky2, kf, obl_cap, quarter=False):
    """Scale an increment by k/kz per propagating plane-wave mode."""
    nT = dp.shape[2]
    D = _fwd_xy(jnp.fft.rfft(dp, axis=2), quarter)
    kk, k, prop, kz = _spectral_grids(D.shape, kx2, ky2, kf)
    obl = jnp.where(prop, jnp.minimum(k / jnp.maximum(kz, 1e-6 * k + 1e-30),
                                      obl_cap), 1.0)
    D = _inv_xy(D * obl.astype(D.dtype), quarter)
    return jnp.fft.irfft(D, n=nT, axis=2).astype(dp.dtype)


@jit
def _apply_gain_f(p, gain_f):
    nT = p.shape[2]
    P = jnp.fft.rfft(p, axis=2) * gain_f[None, None, :]
    return jnp.fft.irfft(P, n=nT, axis=2).astype(p.dtype)


@partial(jit, static_argnames=('quarter',))
def _apply_gain_angle(p, table, kx2, ky2, kf, quarter=False):
    """table (n_sin, nF): gain versus sin(theta) = k_perp / k and frequency."""
    nT = p.shape[2]
    P = _fwd_xy(jnp.fft.rfft(p, axis=2), quarter)
    kk = kx2[:, None, None] + ky2[None, :, None]
    k = kf[None, None, :]
    s = jnp.clip(jnp.sqrt(kk) / jnp.maximum(k, 1e-30), 0.0, 1.0)
    idx = jnp.round(s * (table.shape[0] - 1)).astype(jnp.int32)
    fi = jnp.arange(table.shape[1])[None, None, :]
    P = _inv_xy(P * table[idx, fi].astype(P.dtype), quarter)
    return jnp.fft.irfft(P, n=nT, axis=2).astype(p.dtype)


@jit
def _damp(p, gx, gy, gt):
    """Absorbing layers: p * exp(-(gx + gy + gt)), profiles already times dz.

    Returns the field and the per-pixel loss of sum_t p^2.
    """
    q = p * jnp.exp(-(gx[:, None, None] + gy[None, :, None]
                      + gt[None, None, :]))
    return q, jnp.sum((p - q) * (p + q), axis=2)


@jit
def _inject_bowl(p, zb, weight, cos_s, z_lo, z_hi, tau, c, f0, n_flat, n_ramp):
    """Add the bowl annulus whose surface depth lies in (z_lo, z_hi].

    The waveform of a surface point at depth zb is the burst delayed to
    retarded time -zb / c, advanced by the oblique travel from zb to z_hi.
    """
    m = ((zb > z_lo) & (zb <= z_hi)).astype(p.dtype) * weight
    delay = -zb / c - (1.0 - cos_s) * (z_hi - zb) / c
    t = tau[None, None, :] - delay[:, :, None]
    T = 1.0 / f0
    half = (n_flat / 2 + n_ramp) * T
    env = jnp.clip((half - jnp.abs(t)) / (n_ramp * T), 0.0, 1.0)
    s = 0.5 * (1.0 - jnp.cos(jnp.pi * env)) * jnp.sin(2 * jnp.pi * f0 * t)
    return p + (m[:, :, None] * s).astype(p.dtype)


# ---------------------------------------------------------------------------
# March
# ---------------------------------------------------------------------------
def _esum(q):
    """sum of q^2 over the plane, accumulated in double precision on the host."""
    return float(np.asarray(jnp.sum(q * q, axis=2), np.float64).sum())


def _layer_at(layers, z):
    cur = layers[0]
    for L in layers:
        if z >= L.z_start - 1e-12:
            cur = L
    return cur


def _alpha_vectors(layer, f, f0):
    """alpha (Np/m) and the Kramers-Kronig alpha* on the rfft axis."""
    if layer.alpha0 == 0:
        z = np.zeros_like(f)
        return z, z
    y = layer.y
    conv = layer.alpha0 * 100.0 * NP_PER_DB / (1e6 ** y)      # Np/m/Hz^y
    fs = np.maximum(f, f[1] / 2)
    alpha = conv * f ** y
    if abs(y - 1.0) < 1e-6:
        a_star = -(2.0 / np.pi) * conv * fs * np.log(fs / f0)
    elif abs(y - 2.0) < 1e-6:
        a_star = np.zeros_like(f)
    else:
        a_star = conv * np.tan(np.pi * y / 2) * (fs ** y - fs * f0 ** (y - 1))
    a_star = np.where(f > 0, a_star, 0.0)
    return alpha, a_star


def march(field0, grid: Grid, cfg: MarchConfig, z0: float, z1: float,
          source: Optional[BowlSource] = None,
          capture_z: Sequence[float] = (),
          callback: Optional[Callable] = None,
          map_dz: Optional[float] = None,
          lowpass_map: bool = False):
    """March a field from z0 to z1.

    Parameters
    ----------
    field0 : (nX, nY, nT) pressure on the plane z0, or None for zeros
        (a bowl source then creates the field).
    capture_z : planes at which the full field is copied to the host
        (the hand-off to a second stage).
    map_dz : if given, full (x, y) maps are accumulated over axial bins of
        this width and returned under 'maps' (see below). The bins conserve
        energy, so they also remove the sample-to-sample ripple of the
        shock heat. Steps never straddle a bin edge.
    lowpass_map : also map the energy removed by the lateral low-pass
        filter (one extra inverse transform per step).

    Returns a dict. With nz steps and the central row y = 0:
      z (nz,), dz (nz,)
      p_pos, p_neg (nz,)                on-axis peak pressures [Pa]
      waveform (nT, nz)                 on-axis waveform [Pa]
      ppp_xz, pnp_xz (nX, nz)           peak pressures on the central row
      fluence_xz (nX, nz)               sum p^2 dT / (rho c) [J/m^2]
      Q_abs_xz, Q_shock_xz (nX, nz)     heat per burst [J/m^3]
      Q_abs_plane, Q_shock_plane (nz,)  heat per unit length [J/m]
      L_abs, L_shock, L_lowpass, L_evanescent, L_boundary, L_filter,
      L_interface, E_source (nz,)       budget of the plane energy [J]
      E_plane (nz,)                     plane energy after the step [J]
      E_start                           plane energy of field0 [J]
      closure                           residual / max(sum of losses, tiny)
      obliquity (nz,)                   power-weighted <k/kz>
      captured {z: field}, field (final), x, y, tau
      maps (when map_dz is given): dict with z_edges (nb+1,), z (nb,) and
        (nX, nY, nb) arrays Q_abs, Q_shock [J/m^3], L_boundary and
        L_lowpass [J/m^3, raw losses, not heat], fluence [J/m^2] at the
        end of each bin.

    Plane-integrated quantities include the factor 4 of a quarter grid.
    """
    f0 = cfg.f0
    layers = sorted(cfg.layers, key=lambda L: L.z_start)
    nX, nY, nT = grid.nX, grid.nY, grid.nT
    dT = grid.dT
    f = np.fft.rfftfreq(nT, dT)
    nF = len(f)
    wf = np.full(nF, 2.0)
    wf[0] = 1.0
    if nT % 2 == 0:
        wf[-1] = 1.0
    quarter = bool(grid.quarter)
    sym = 4.0 if quarter else 1.0          # plane integrals of a quarter grid
    _kx2, _ky2 = grid.k2_axes()
    kx2 = jnp.asarray(_kx2, jnp.float32)
    ky2 = jnp.asarray(_ky2, jnp.float32)
    wf_j = jnp.asarray(wf, jnp.float32)
    if cfg.lateral_lowpass > 0 and min(nX, nY) > 4:
        kn = np.pi / max(grid.dX, grid.dY)
        lp_k2 = float((cfg.lateral_lowpass * kn) ** 2)
    else:
        lp_k2 = np.inf

    # absorbing layers (profiles in Np per metre of march)
    lam0 = layers[0].c / f0
    g_edge = cfg.boundary_strength / lam0

    def _profile(coord, width):
        if width <= 0:
            return np.zeros_like(coord)
        edge = np.abs(coord).max()
        s = np.clip((np.abs(coord) - (edge - width)) / width, 0.0, 1.0)
        return g_edge * s ** 2
    gx = _profile(grid.x, cfg.boundary_width if nX > 4 else 0.0)
    gy = _profile(grid.y, cfg.boundary_width if nY > 4 else 0.0)
    gt = _profile(grid.tau, cfg.time_taper)
    has_damp = bool(gx.any() or gy.any() or gt.any())
    gx, gy, gt = (jnp.asarray(v, jnp.float32) for v in (gx, gy, gt))
    tau_j = jnp.asarray(grid.tau, jnp.float32)

    if field0 is None:
        p = jnp.zeros((nX, nY, nT), jnp.float32)
    else:
        p = jnp.asarray(field0, jnp.float32)
        if p.shape != (nX, nY, nT):
            raise ValueError(f'field0 shape {p.shape} != grid {(nX, nY, nT)}')

    if source is not None:
        r2 = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
        # fraction of each pixel inside the aperture (ns x ns sub-points), so
        # that the radiating area does not depend on how the rim falls on
        # the grid
        ns = 6
        off = (np.arange(ns) + 0.5) / ns - 0.5
        cover = np.zeros_like(r2)
        for ox in off:
            for oy in off:
                rs2 = ((grid.x[:, None] + ox * grid.dX) ** 2
                       + (grid.y[None, :] + oy * grid.dY) ** 2)
                cover += (rs2 <= source.radius ** 2) & (rs2 >= source.inner_radius ** 2)
        cover /= ns * ns
        ap = cover > 0
        r2c = np.clip(r2, source.inner_radius ** 2, source.radius ** 2)
        zb_np = source.roc - np.sqrt(np.maximum(source.roc ** 2 - r2c, 0.0))
        cos_np = np.sqrt(np.maximum(1.0 - r2c / source.roc ** 2, 1e-6))
        if source.apodization == 'oneil':
            wgt = source.p0 / cos_np ** 2
        elif source.apodization == 'uniform':
            wgt = np.full_like(r2, source.p0)
        else:
            raise ValueError(f'unknown apodization {source.apodization!r}')
        wgt = np.where(ap, wgt * cover, 0.0)
        zb_np = np.where(ap, zb_np, -1.0)       # never selected
        zb_j = jnp.asarray(zb_np, jnp.float32)
        wgt_j = jnp.asarray(wgt, jnp.float32)
        cos_j = jnp.asarray(cos_np, jnp.float32)
        src_end = float(source.depth)
    else:
        src_end = -np.inf

    if map_dz is not None:
        nb = max(1, int(np.ceil((z1 - z0) / map_dz - 1e-9)))
        map_edges = z0 + map_dz * np.arange(nb + 1)
        map_edges[-1] = z1
        acc = {k: jnp.zeros((nX, nY), jnp.float32)
               for k in ('Q_abs', 'Q_shock', 'L_boundary', 'L_lowpass')}
        maps = {k: [] for k in ('Q_abs', 'Q_shock', 'L_boundary', 'L_lowpass',
                                'fluence')}
        bin_i = 0
    else:
        map_edges = np.array([])
    events = sorted({float(z) for z in capture_z}
                    | {float(F.z) for F in cfg.filters}
                    | {float(L.z_start) for L in layers[1:]}
                    | {float(z) for z in map_edges[1:]})
    events = [z for z in events if z0 < z <= z1 + 1e-12]
    filters_left = sorted([F for F in cfg.filters if z0 < F.z <= z1 + 1e-12],
                          key=lambda F: F.z)
    capture_left = sorted(float(z) for z in capture_z)

    def _plane_energy(q, layer):
        return sym * _esum(q) * dT * grid.dX * grid.dY / (layer.rho * layer.c)

    cx, cy = (0, 0) if quarter else (nX // 2, nY // 2)
    out = {k: [] for k in (
        'z', 'dz', 'p_pos', 'p_neg', 'waveform', 'ppp_xz', 'pnp_xz',
        'fluence_xz', 'Q_abs_xz', 'Q_shock_xz', 'Q_abs_plane', 'Q_shock_plane',
        'L_abs', 'L_shock', 'L_lowpass', 'L_evanescent', 'L_boundary',
        'L_filter', 'L_interface', 'E_source', 'E_plane', 'obliquity')}
    captured = {}

    z = float(z0)
    layer = _layer_at(layers, z + 1e-12)
    E_start = _plane_energy(p, layer)
    obl_mean = 1.0
    tiny = 1e-12 * max(cfg.dz_max, 1e-9)

    while z < z1 - tiny:
        layer = _layer_at(layers, z + tiny)
        N = layer.beta / (2.0 * layer.rho * layer.c ** 3) if cfg.nonlinear else 0.0
        to_J = sym * dT * grid.dX * grid.dY / (layer.rho * layer.c)   # sum p^2 -> J
        pmax = float(jnp.max(jnp.abs(p)))

        dz = cfg.dz_max
        if N > 0 and pmax > 0:
            dz = min(dz, cfg.split_cfl * dT / (2.0 * N * pmax))
        nxt = [e for e in events if e > z + tiny]
        if nxt:
            dz = min(dz, nxt[0] - z)
        dz = min(dz, z1 - z)
        z_new = z + dz

        alpha, a_star = _alpha_vectors(layer, f, f0)
        kf = jnp.asarray(2 * np.pi * f / layer.c, jnp.float32)
        alpha_j = jnp.asarray(alpha, jnp.float32)
        a_star_j = jnp.asarray(a_star, jnp.float32)

        scal = obl_mean if cfg.nonlinear_obliquity in ('scalar', 'mode') else 1.0
        if not np.isfinite(scal) or scal < 1.0:
            scal = 1.0                       # empty field (before injection)
        N_eff = N * (scal if cfg.nonlinear_obliquity == 'scalar' else 1.0)

        def nl_half(q, scal=scal, N_eff=N_eff):
            if N_eff == 0:
                return q, jnp.zeros((nX, nY), jnp.float32)
            pm = float(jnp.max(jnp.abs(q)))
            n_sub = max(1, int(np.ceil(2.0 * N_eff * pm * (dz / 2) / dT / cfg.cfl)))
            if cfg.nonlinear_obliquity == 'mode':
                n_sub = max(1, int(np.ceil(n_sub * cfg.obliquity_cap)))
            q1, loss = _nl_advance(q, N_eff * (dz / 2) / n_sub / dT, n_sub)
            if cfg.nonlinear_obliquity == 'mode':
                q1 = q + _obliquity_scale(q1 - q, kx2, ky2, kf,
                                          cfg.obliquity_cap, quarter=quarter)
                loss = jnp.sum((q - q1) * (q + q1), axis=2)
            return q1, loss

        p, loss1 = nl_half(p)
        p, q_abs, q_lp, obl_new, e_evan, e_lp, e_abs = _linear_step(
            p, dz, kx2, ky2, kf, wf_j, alpha_j, a_star_j, lp_k2,
            cfg.obliquity_cap, abs_obl=cfg.absorption_obliquity,
            quarter=quarter, lp_map=lowpass_map)
        e_bdy = 0.0
        q_bdy = None
        if has_damp:
            p, q_bdy = _damp(p, gx * dz, gy * dz, gt * dz)
            e_bdy = float(np.asarray(q_bdy, np.float64).sum())
        p, loss2 = nl_half(p)
        loss_nl = loss1 + loss2
        obl_mean = float(obl_new)
        if not np.isfinite(obl_mean) or obl_mean < 1.0:
            obl_mean = 1.0

        # source, filters, interface and captures at the end plane
        e_src = e_filt = e_int = 0.0
        if source is not None and z < src_end:
            e0 = _esum(p)
            p = _inject_bowl(p, zb_j, wgt_j, cos_j, z, z_new, tau_j, layer.c,
                             source.f0, source.n_flat, source.n_ramp)
            e_src = _esum(p) - e0
        while filters_left and filters_left[0].z <= z_new + tiny:
            F = filters_left.pop(0)
            e0 = _esum(p)
            if F.angle:
                s = np.linspace(0.0, 1.0, F.n_sin)
                table = np.asarray(F.gain(f, s), np.float32).reshape(F.n_sin, nF)
                p = _apply_gain_angle(p, jnp.asarray(table), kx2, ky2, kf,
                                      quarter=quarter)
            else:
                g = F.gain(f) if callable(F.gain) else F.gain
                p = _apply_gain_f(p, jnp.asarray(np.asarray(g, np.float32)))
            e_filt += e0 - _esum(p)
        E_plane = _esum(p) * to_J
        nxt_layer = _layer_at(layers, z_new + tiny)
        if nxt_layer is not layer:
            Z1, Z2 = layer.rho * layer.c, nxt_layer.rho * nxt_layer.c
            T = 2.0 * Z2 / (Z1 + Z2) if cfg.interface_transmission else 1.0
            p = p * T
            E_new = sym * _esum(p) * dT * grid.dX * grid.dY / Z2
            e_int = E_plane - E_new            # reflected (or frame change)
            E_plane = E_new
        while capture_left and capture_left[0] <= z_new + tiny:
            zc = capture_left.pop(0)
            if zc > z0:
                captured[zc] = np.asarray(p)

        heat = 1.0 / (layer.rho * layer.c) * dT / dz           # sum p^2 -> J/m^3
        row = p[:, cy, :]
        if quarter and nX > 2 and nY > 2:
            # even field sampled at r^2 = (dX^2 + dY^2) / 4 and 9 times that:
            # second-order extrapolation to the axis
            ax = (9.0 * np.asarray(p[0, 0, :]) - np.asarray(p[1, 1, :])) / 8.0
        else:
            ax = np.asarray(p[cx, cy, :])
        out['z'].append(z_new)
        out['dz'].append(dz)
        out['p_pos'].append(float(ax.max()))
        out['p_neg'].append(float(ax.min()))
        out['waveform'].append(ax)
        out['ppp_xz'].append(np.asarray(jnp.max(row, axis=1)))
        out['pnp_xz'].append(np.asarray(jnp.min(row, axis=1)))
        out['fluence_xz'].append(np.asarray(jnp.sum(row * row, axis=1))
                                 * dT / (nxt_layer.rho * nxt_layer.c))
        out['Q_abs_xz'].append(np.asarray(q_abs[:, cy]) * heat)
        out['Q_shock_xz'].append(np.asarray(loss_nl[:, cy]) * heat / scal)
        dA = sym * grid.dX * grid.dY
        if map_dz is not None:
            e2h = dT / (layer.rho * layer.c)                    # sum p^2 -> J/m^2
            acc['Q_abs'] = acc['Q_abs'] + q_abs * e2h
            acc['Q_shock'] = acc['Q_shock'] + loss_nl * (e2h / scal)
            acc['L_lowpass'] = acc['L_lowpass'] + q_lp * e2h
            if q_bdy is not None:
                acc['L_boundary'] = acc['L_boundary'] + q_bdy * e2h
            if z_new >= map_edges[bin_i + 1] - tiny:
                width = map_edges[bin_i + 1] - map_edges[bin_i]
                for k in acc:
                    maps[k].append(np.asarray(acc[k]) / width)
                    acc[k] = jnp.zeros((nX, nY), jnp.float32)
                maps['fluence'].append(np.asarray(jnp.sum(p * p, axis=2))
                                       * dT / (nxt_layer.rho * nxt_layer.c))
                bin_i = min(bin_i + 1, len(map_edges) - 2)
        out['Q_abs_plane'].append(float(jnp.sum(q_abs)) * heat * dA)
        out['Q_shock_plane'].append(float(jnp.sum(loss_nl)) * heat * dA / scal)
        out['L_abs'].append(float(e_abs) * to_J)
        out['L_shock'].append(float(jnp.sum(loss_nl)) * to_J)
        out['L_lowpass'].append(float(e_lp) * to_J)
        out['L_evanescent'].append(float(e_evan) * to_J)
        out['L_boundary'].append(e_bdy * to_J)
        out['L_filter'].append(e_filt * to_J)
        out['L_interface'].append(e_int)
        out['E_source'].append(e_src * to_J)
        out['E_plane'].append(E_plane)
        out['obliquity'].append(obl_mean)
        if callback is not None:
            callback(z_new, p)
        if cfg.verbose and len(out['z']) % 50 == 0:
            print(f'  z = {z_new*1e3:8.3f} mm  dz = {dz*1e6:7.2f} um  '
                  f'p+ = {ax.max()/1e6:7.2f} MPa  <k/kz> = {obl_mean:.3f}')
        z = z_new

    res = {}
    for k, v in out.items():
        a = np.asarray(v)
        res[k] = a.T if a.ndim == 2 else a
    losses = sum(res[k].sum() for k in ('L_abs', 'L_shock', 'L_lowpass',
                                         'L_evanescent', 'L_boundary',
                                         'L_filter', 'L_interface'))
    E_end = res['E_plane'][-1] if len(res['z']) else E_start
    resid = E_start + res['E_source'].sum() - losses - E_end
    res['E_start'] = E_start
    res['closure'] = float(resid / max(abs(losses), 1e-300))
    res['closure_abs'] = float(resid)
    res['captured'] = captured
    res['field'] = np.asarray(p)
    res['x'], res['y'], res['tau'] = grid.x, grid.y, grid.tau
    if map_dz is not None:
        res['maps'] = {k: np.stack(v, axis=-1) for k, v in maps.items()}
        res['maps']['z_edges'] = map_edges
        res['maps']['z'] = 0.5 * (map_edges[1:] + map_edges[:-1])
    return res


# ---------------------------------------------------------------------------
# Two-stage design, resampling, hand-off
# ---------------------------------------------------------------------------
def resample_field(fld, g_from: Grid, g_to: Grid, edge_taper: float = 0.1):
    """Band-limited resampling of a plane field onto a finer, smaller grid.

    The field is cropped about x = y = 0 and tau = 0 to the extent of
    ``g_to`` and Fourier-interpolated. The ratios dX_from / dX_to,
    dY_from / dY_to and dT_from / dT_to must be integers. A cosine taper
    over ``edge_taper`` of each cropped axis removes the truncation step.
    """
    if g_from.quarter != g_to.quarter:
        raise ValueError('both grids must be full or both quarter')
    out = np.asarray(fld, np.float32)
    for ax, (n_f, d_f, n_t, d_t) in enumerate((
            (g_from.nX, g_from.dX, g_to.nX, g_to.dX),
            (g_from.nY, g_from.dY, g_to.nY, g_to.dY),
            (g_from.nT, g_from.dT, g_to.nT, g_to.dT))):
        m = d_f / d_t
        mi = int(round(m))
        if abs(m - mi) > 1e-6 or mi < 1:
            raise ValueError(f'axis {ax}: spacing ratio {m} is not an integer')
        if n_t % mi:
            raise ValueError(f'axis {ax}: target size {n_t} not a multiple of {mi}')
        nc = n_t // mi                       # coarse points kept
        if nc > n_f:
            raise ValueError(f'axis {ax}: target extent exceeds the source grid')
        if g_from.quarter and ax < 2:
            # quadrant: keep the samples next to the axis, taper the far
            # edge only, interpolate with a zero-padded cosine transform
            out = np.take(out, np.arange(nc), axis=ax)
            nt = max(1, int(round(edge_taper * nc)))
            if nc < n_f and nt > 1:
                w = np.ones(nc)
                w[-nt:] = 0.5 * (1 + np.cos(np.pi * (np.arange(nt) + 0.5) / nt))
                shape = [1, 1, 1]
                shape[ax] = nc
                out = out * w.reshape(shape).astype(np.float32)
            if mi > 1:
                C = sfft.dct(out, type=2, axis=ax, norm='ortho')
                pad = [(0, 0)] * 3
                pad[ax] = (0, nc * (mi - 1))
                out = (sfft.idct(np.pad(C, pad), type=2, axis=ax, norm='ortho')
                       * np.sqrt(mi)).astype(np.float32)
            continue
        lo = n_f // 2 - nc // 2              # keeps index n//2 at the centre
        out = np.take(out, np.arange(lo, lo + nc), axis=ax)
        nt = max(1, int(round(edge_taper * nc)))
        if nc < n_f and nt > 1:
            w = np.ones(nc)
            ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(nt) + 0.5) / nt))
            w[:nt], w[-nt:] = ramp, ramp[::-1]
            shape = [1, 1, 1]
            shape[ax] = nc
            out = out * w.reshape(shape).astype(np.float32)
        if mi > 1:
            S = np.fft.fftshift(np.fft.fft(out, axis=ax), axes=ax)
            pad = [(0, 0)] * 3
            n_new = nc * mi
            left = n_new // 2 - nc // 2
            pad[ax] = (left, n_new - nc - left)
            S = np.pad(S, pad)
            out = (np.fft.ifft(np.fft.ifftshift(S, axes=ax), axis=ax).real
                   * mi).astype(np.float32)
    return out


@dataclass
class TwoStageDesign:
    grid1: Grid
    grid2: Grid
    z_handoff: float          # from the bowl apex (m)
    z_end: float
    cfg1: MarchConfig
    cfg2: MarchConfig
    source: BowlSource
    notes: dict = _dc_field(default_factory=dict)


def _even(n, mult=2):
    return int(np.ceil(n / mult) * mult)


def design_two_stage(f0, roc, fnum, layers, *, handoff_before_focus,
                     end_after_focus, harmonics1=4, harmonics2=12,
                     ppp1=32, ppp2=64, n_flat=8.0, n_ramp=1.5,
                     margin_wavelengths=6.0, dz_wavelengths=0.125,
                     filters=(), nonlinear_obliquity='scalar',
                     bytes_per_sample=26.0, quarter=False):
    """Grids for a bowl-to-hand-off stage and a hand-off-through-focus stage.

    Stage 1 covers the full aperture with a lateral grid that resolves
    ``harmonics1`` harmonics at the rim angle. Use at least 4: with 2 the
    linear focal pressure of the injected bowl is 12 to 15 % low, with 4 it
    is within 0.5 % of O'Neil's p0 k h at F/0.7, F/1 and F/1.5. Stage 2 covers the converging
    cone from the hand-off plane with ``harmonics2`` harmonics. dX1 / dX2
    and dT1 / dT2 are integers. ``quarter=True`` stores one quadrant of the
    axisymmetric problem (4 times fewer samples). The returned ``notes`` hold sample counts
    and a memory estimate. bytes_per_sample = 26 is the peak measured on an
    RTX A6000 at 0.1e9 and 0.4e9 samples (JAX allocator statistics).
    """
    c = sorted(layers, key=lambda L: L.z_start)[0].c
    lam = c / f0
    radius = roc / (2.0 * fnum)
    th = np.arcsin(radius / roc)
    src = BowlSource(roc=roc, radius=radius, f0=f0, n_flat=n_flat, n_ramp=n_ramp)
    margin = margin_wavelengths * lam

    dX2 = lam / (2.0 * np.sin(th) * harmonics2)
    m = max(1, int(np.floor(harmonics2 / harmonics1)))
    dX1 = dX2 * m
    mt = max(1, int(round(ppp2 / ppp1)))
    dT2 = 1.0 / (f0 * ppp2)
    dT1 = dT2 * mt

    # stage 1: aperture plus absorbing layers; time window holds the burst
    # and the retarded-time spread roc (1 - cos th) / c of the surface
    half1 = radius + 2 * margin
    n1 = _even(2 * half1 / dX1, 2)
    spread1 = roc * (1 - np.cos(th)) / c
    t_margin = 3.0 / f0
    span1 = src.burst_duration + spread1 + 4 * t_margin
    nT1 = _even(span1 / dT1, 2)
    g1 = Grid(n1, n1, nT1, dX1, dX1, dT1)
    if quarter:
        g1 = Grid(n1 // 2, n1 // 2, nT1, dX1, dX1, dT1, quarter=True)

    # stage 2: cone from the hand-off plane, same margins
    d = handoff_before_focus
    half2 = max(d, end_after_focus) * np.tan(th) + 2 * margin
    n2 = _even(2 * half2 / dX2, 2 * m)
    spread2 = max(d, end_after_focus) * (1 / np.cos(th) - 1) / c
    span2 = src.burst_duration + 2 * spread2 + 4 * t_margin
    nT2 = _even(span2 / dT2, 2 * mt)
    if nT2 // mt > nT1:
        nT2 = (nT1 // 2) * 2 * mt
    if n2 // m > n1:
        n2 = (n1 // 2) * 2 * m
    g2 = Grid(n2, n2, nT2, dX2, dX2, dT2)
    if quarter:
        g2 = Grid(n2 // 2, n2 // 2, nT2, dX2, dX2, dT2, quarter=True)

    common = dict(f0=f0, layers=list(layers), dz_max=dz_wavelengths * lam,
                  boundary_width=margin, time_taper=t_margin,
                  nonlinear_obliquity=nonlinear_obliquity)
    z_h = roc - d
    cfg1 = MarchConfig(filters=[F for F in filters if F.z <= z_h], **common)
    cfg2 = MarchConfig(filters=[F for F in filters if F.z > z_h], **common)
    notes = dict(
        rim_angle_deg=float(np.degrees(th)), bowl_depth=float(src.depth),
        samples1=g1.n_samples, samples2=g2.n_samples,
        est_gpu_gb1=g1.n_samples * bytes_per_sample / 2 ** 30,
        est_gpu_gb2=g2.n_samples * bytes_per_sample / 2 ** 30,
        steps1_min=int(np.ceil(z_h / cfg1.dz_max)),
        steps2_min=int(np.ceil((d + end_after_focus) / cfg2.dz_max)),
        linear_focal_gain=float(2 * np.pi / lam * src.depth))
    return TwoStageDesign(g1, g2, z_h, roc + end_after_focus, cfg1, cfg2, src, notes)


def _field_energy(fld, grid: Grid, layer: Layer):
    sym = 4.0 if grid.quarter else 1.0
    e = float(np.sum(np.asarray(fld, np.float64) ** 2))
    return sym * e * grid.dT * grid.dX * grid.dY / (layer.rho * layer.c)


def refine_time(design: TwoStageDesign, factor: int = 2):
    """Same design with the stage-2 time step divided by ``factor``."""
    g = design.grid2
    g2 = _replace(g, nT=g.nT * factor, dT=g.dT / factor)
    return _replace(design, grid2=g2)


def run_two_stage(design: TwoStageDesign, p0: float, nonlinear: bool = True,
                  stage2: bool = True, map_dz: Optional[float] = None,
                  lowpass_map: bool = False, stage1=None):
    """Bowl surface to the hand-off plane, then the fine grid through focus.

    Returns (stage1, stage2, handoff) where handoff is the resampled field
    on design.grid2 at z = design.z_handoff. With stage2=False the second
    march is skipped (use export_handoff to pass the plane to another
    solver) and stage2 is None. ``map_dz`` and ``lowpass_map`` are passed
    to the stage-2 march. ``stage1=(r1, field)`` reuses a finished stage 1
    (its result dict and its final field on design.grid1).

    stage1['handoff_energy'] holds the plane energy before and after the
    crop and resampling [J] and the fraction lost.
    """
    c1 = _replace(design.cfg1, nonlinear=nonlinear)
    if stage1 is None:
        src = _replace(design.source, p0=p0)
        r1 = march(None, design.grid1, c1, 0.0, design.z_handoff, source=src)
        f1 = r1['field']
        r1['field'] = None
    else:
        r1, f1 = stage1
    hand = resample_field(f1, design.grid1, design.grid2)
    layer = _layer_at(sorted(c1.layers, key=lambda L: L.z_start),
                      design.z_handoff + 1e-12)
    e_before = _field_energy(f1, design.grid1, layer)
    e_after = _field_energy(hand, design.grid2, layer)
    r1['handoff_energy'] = dict(before=e_before, after=e_after,
                                lost_fraction=1.0 - e_after / max(e_before, 1e-300))
    if not stage2:
        return r1, None, hand
    c2 = _replace(design.cfg2, nonlinear=nonlinear)
    r2 = march(hand, design.grid2, c2, design.z_handoff, design.z_end,
               map_dz=map_dz, lowpass_map=lowpass_map)
    return r1, r2, hand


def unfold_quarter(fld):
    """Mirror a quadrant field (x > 0, y > 0) to the full plane.

    The result has 2 nX by 2 nY samples at x = (i - nX + 1/2) dX, so the
    axis lies between the two central samples.
    """
    f = np.asarray(fld)
    f = np.concatenate([f[::-1], f], axis=0)
    return np.concatenate([f[:, ::-1], f], axis=1)


def export_handoff(path, fld, grid: Grid, z_plane: float, layer: Layer,
                   f0: float, **meta):
    """Write a plane field for another solver (for example Fullwave 2 Ultra).

    The file holds p(x, y, tau) [Pa] on the plane z = z_plane, travelling
    toward +z, with tau = t - z_plane / c the retarded time (lab time on
    that plane up to a constant). x = y = 0 is the beam axis and is at
    index n // 2. The one-way normal particle velocity for a forward wave
    is given per plane-wave component by v_z = p kz / (omega rho).
    """
    np.savez_compressed(
        path, p=np.asarray(fld, np.float32), x=grid.x, y=grid.y, tau=grid.tau,
        dX=grid.dX, dY=grid.dY, dT=grid.dT, z_plane=z_plane, f0=f0,
        c=layer.c, rho=layer.rho, beta=layer.beta, alpha0=layer.alpha0,
        y_pow=layer.y, direction='+z',
        convention='p(x,y,tau), tau = t - z_plane/c, axis at index n//2',
        **meta)


def forward_velocity(fld, grid: Grid, c: float, rho: float):
    """Normal particle velocity v_z(x, y, tau) of a forward-going plane field.

    v_z = p kz / (omega rho) per propagating plane-wave component.
    Evanescent components are dropped. Use with the pressure to drive a
    one-directional source in a two-way solver.
    """
    p = np.asarray(fld, np.float32)
    nT = p.shape[2]
    P = np.fft.fft2(np.fft.rfft(p, axis=2), axes=(0, 1))
    f = np.fft.rfftfreq(nT, grid.dT)
    k = 2 * np.pi * f / c
    kx2 = (2 * np.pi * np.fft.fftfreq(grid.nX, grid.dX)) ** 2
    ky2 = (2 * np.pi * np.fft.fftfreq(grid.nY, grid.dY)) ** 2
    arg = k[None, None, :] ** 2 - (kx2[:, None, None] + ky2[None, :, None])
    cos_t = np.where(arg > 0, np.sqrt(np.maximum(arg, 0)) /
                     np.maximum(k[None, None, :], 1e-30), 0.0)
    V = np.fft.ifft2(P * cos_t / (rho * c), axes=(0, 1))
    return np.fft.irfft(V, n=nT, axis=2).astype(np.float32)


# ---------------------------------------------------------------------------
# Amplitude sweep
# ---------------------------------------------------------------------------
def focal_index(res, z_focus):
    return int(np.argmin(np.abs(res['z'] - z_focus)))


def extrapolate_dt(coarse, fine, ratio: float = 2.0, order: int = 1):
    """Richardson extrapolation of binned heat maps in the time step.

    The heat of a captured shock has an error of first order in dT (about
    one sample of (jump)^2 per shock). ``coarse`` and ``fine`` are the
    'maps' dicts of two marches that differ only in dT (dT_coarse =
    ratio * dT_fine) and share z_edges. Returns a dict with the
    extrapolated Q_abs, Q_shock and their sum Q.
    """
    if not np.allclose(coarse['z_edges'], fine['z_edges']):
        raise ValueError('the two runs must share z_edges (same map_dz)')
    w = ratio ** order
    out = {k: (w * fine[k] - coarse[k]) / (w - 1.0) for k in ('Q_abs', 'Q_shock')}
    out['Q'] = out['Q_abs'] + out['Q_shock']
    out['z_edges'], out['z'] = fine['z_edges'], fine['z']
    return out


def _savable(res):
    """Arrays and scalars of a march result, flattened for np.savez."""
    out = {}
    for k, v in res.items():
        if k in ('captured', 'field') or v is None:
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f'{k}__{kk}'] = np.asarray(vv)
        else:
            out[k] = np.asarray(v)
    return out


def run_amplitude_sweep(design: TwoStageDesign, focal_pressures: Sequence[float],
                        z_focus: Optional[float] = None, stage2: bool = True,
                        map_dz: Optional[float] = None, lowpass_map: bool = False,
                        richardson: bool = False, out_dir: Optional[str] = None,
                        keep_handoff: bool = False):
    """Nonlinear two-stage runs at a list of linear in-situ focal pressures.

    A linear run of the same medium (absorption and filters included) gives
    the focal pressure amplitude per unit source pressure. Each requested
    linear focal pressure [Pa] is converted to a source pressure with it.

    map_dz : axial bin of the full (x, y) heat maps of stage 2.
    richardson : repeat stage 2 with half the time step and extrapolate the
        binned heat (needs map_dz). The result is under 'Q_extrapolated'.
    out_dir : if given, each amplitude is written to
        ``<out_dir>/run_<pf in MPa>.npz`` as soon as it finishes (keys
        ``stage1__*``, ``stage2__*``, ``fine__*``, ``Qx__*``) and dropped
        from memory. The returned runs then hold only scalars and the path.
    keep_handoff : keep or save the hand-off field of each amplitude.

    Returns a dict with 'calibration' (gain, linear results) and 'runs', a
    list with one dict per amplitude holding p0, p_focus_linear, the stage
    results (see ``march``), and for stage 2 the focal waveform at the
    plane of maximum total heat.
    """
    if richardson and map_dz is None:
        raise ValueError('richardson=True needs map_dz')
    z_focus = design.source.roc if z_focus is None else z_focus
    l1, l2, _ = run_two_stage(design, 1.0, nonlinear=False)
    i_f = focal_index(l2, z_focus)
    gain = float(np.abs(l2['waveform'][:, i_f]).max())
    cx = 0 if design.grid2.quarter else design.grid2.nX // 2
    if out_dir is not None:
        import os
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, 'calibration.npz'), gain=gain,
                            **{f'stage1__{k}': v for k, v in _savable(l1).items()},
                            **{f'stage2__{k}': v for k, v in _savable(l2).items()})
    runs = []
    for pf in focal_pressures:
        p0 = pf / gain
        src = _replace(design.source, p0=p0)
        r1 = march(None, design.grid1, _replace(design.cfg1, nonlinear=True),
                   0.0, design.z_handoff, source=src)
        f1 = r1['field']
        r1['field'] = None
        r2 = fine = qx = None
        _, r2, hand = run_two_stage(design, p0, stage2=stage2, map_dz=map_dz,
                                    lowpass_map=lowpass_map, stage1=(r1, f1))
        run = dict(p0=p0, p_focus_linear=pf)
        if r2 is not None:
            q = r2['Q_abs_xz'] + r2['Q_shock_xz']
            j = int(np.argmax(q[cx]))
            run.update(z_max_heat=float(r2['z'][j]), p_pos_max=float(r2['p_pos'].max()),
                       p_neg_min=float(r2['p_neg'].min()),
                       closure1=r1['closure'], closure2=r2['closure'],
                       focal_waveform=r2['waveform'][:, j])
            r2['field'] = None
            if richardson:
                _, fine, _ = run_two_stage(refine_time(design), p0, map_dz=map_dz,
                                           stage1=(r1, f1))
                fine['field'] = None
                qx = extrapolate_dt(r2['maps'], fine['maps'])
        del f1
        if out_dir is not None:
            path = os.path.join(out_dir, f'run_{pf / 1e6:07.3f}MPa.npz')
            blob = {f'stage1__{k}': v for k, v in _savable(r1).items()}
            for tag, r in (('stage2', r2), ('fine', fine)):
                if r is not None:
                    blob.update({f'{tag}__{k}': v for k, v in _savable(r).items()})
            if qx is not None:
                blob.update({f'Qx__{k}': v for k, v in qx.items()})
            if keep_handoff:
                blob['handoff'] = hand
            np.savez_compressed(path, p0=p0, p_focus_linear=pf, **blob)
            run['path'] = path
        else:
            run.update(stage1=r1, stage2=r2, fine=fine, Q_extrapolated=qx)
            if keep_handoff:
                run['handoff'] = hand
        runs.append(run)
    return dict(calibration=dict(gain=gain, stage1=l1, stage2=l2), runs=runs)


def smooth_axial(H, z, window):
    """Energy-conserving running mean of H(..., nz) along a non-uniform z.

    The heat of a captured shock ripples along z with the sub-sample
    position of the shock. The cumulative heat is smooth. This differences
    the cumulative heat over ``window`` (m).
    """
    z = np.asarray(z, float)
    edges = np.concatenate([[z[0] - (z[1] - z[0])], z])
    dz = np.diff(edges)
    cum = np.concatenate([np.zeros(H.shape[:-1] + (1,)),
                          np.cumsum(H * dz, axis=-1)], axis=-1)
    lo = np.clip(z - window / 2, edges[0], edges[-1])
    hi = np.clip(z + window / 2, edges[0], edges[-1])

    def interp(q):
        flat = cum.reshape(-1, cum.shape[-1])
        return np.stack([np.interp(q, edges, r) for r in flat]).reshape(
            H.shape[:-1] + (len(q),))
    return (interp(hi) - interp(lo)) / np.maximum(hi - lo, 1e-300)

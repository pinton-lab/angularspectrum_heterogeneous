# Angular Spectrum Method for Nonlinear Ultrasound Propagation

A three-dimensional nonlinear acoustic propagation solver based on the modified angular spectrum method (ASM), with extensions for heterogeneous tissue and immersed curved-source transducers.

## Features

- **Split-step propagation**: Strang splitting of diffraction (FFT-based angular spectrum), nonlinear distortion (Burgers equation), and frequency-dependent attenuation with Kramers-Kronig dispersion
- **Nonlinear flux schemes**: First-order Rusanov and second-order Kurganov-Tadmor (KT) with MUSCL reconstruction, SSP-RK2, and adaptive CFL sub-cycling
- **Heterogeneous propagation**: Phase-and-amplitude screens derived from CT data for transcranial ultrasound through skull bone
- **Immersed bowl sources**: Plane-by-plane source injection for spherical-bowl transducers (e.g., TIPS annular phased array)
- **Enhanced absorbing boundaries**: Wendland C2 taper, frequency-weighted damping, and Engquist-Majda super-absorbing correction (2.4x reflection reduction)
- **Intensity-loss tracking**: Spatially resolved absorbed-energy maps for radiation-force and thermal dose calculations (`useAttenLoss`), optionally including the energy dissipated at shocks and the obliquity correction (`useShockHeat`)
- **GPU acceleration**: JAX-based implementation with JIT compilation; opt-in `useGPUReductions` keeps per-step reductions on the device, and `JAX_ENABLE_X64=0` switches to FP32 for parameter sweeps on workstation GPUs
- **Diagnostic imagery**: Runtime 3×3 dashboards every N march steps and an end-of-run summary report (Isppa / MI / PNP / PPP cross-sections, harmonics-vs-z, boundary-leakage and stability checks, `metrics.json`)
- **Pre-flight sanity report**: Single-page LaTeX/PDF report with grid / pulse / material / numerics tables and an IC panels figure, plus per-screen phase + amplitude maps when phase screens are configured
- **Sub-sample TOF extraction**: Optional matched-filter-parabolic or envelope-based time-of-flight tracking per (x, y) at every z step
- **2-D solves**: `angular_spectrum_solve_2d` propagates (x, t) fields exactly (singleton-y reduction of the 3-D solver) for fast Cartesian 2-D studies

## Requirements

- Python 3.10+
- JAX (with GPU support recommended)
- NumPy
- SciPy (for `tof_extraction`)
- Matplotlib (for diagnostics + pre-flight)
- h5py (for transcranial validation)
- pdflatex (optional; pre-flight report falls back to `.tex` only when missing)

## Quick Start

```python
from angular_spectrum_solver import SolverParams, angular_spectrum_solve

# Define parameters
params = SolverParams(
    dX=3.08e-4, dY=3.08e-4, dT=4e-8,
    c0=1540.0, rho0=1000.0,
    beta=3.5, alpha0=0.5, f0=1e6,
    propDist=0.065,
    useSplitStep=True,
    fluxScheme='kt',
    boundaryProfile='wendland',
    useFreqWeightedBoundary=True,
    useSuperAbsorbing=True,
)

# initial_field: ndarray of shape (nX, nY, nT)
field, pnp, ppp, pI, pIloss, zaxis, pax = angular_spectrum_solve(
    initial_field, params
)
```

### Bowl Transducer Source

```python
from angular_spectrum_solver import make_bowl_source_planes

source_planes, bowl_depth = make_bowl_source_planes(
    xaxis, yaxis, taxis,
    f0=1e6, c0=1540.0, p0=400e3,
    radius=46e-3, roc=80e-3, dZ=dZ,
    focus=50e-3, inner_radius=20.5e-3,
    n_elements=8,
)

# First slice is the initial field; remaining are injected during propagation
initial_field = source_planes[0][1]
params.sourcePlanes = source_planes[1:]
```

### Pre-flight + runtime diagnostics (default-on, opt-out)

The solver runs two validation pipelines automatically every time
`angular_spectrum_solve` is called:

* **Pre-flight sanity report** before the solve starts — single-page
  LaTeX/PDF under `params.preflightDir` (default `./preflight`) with
  grid / pulse / material / numerics tables, an IC panels figure, and
  automatic warnings for under-resolved grids, pulses touching the
  time-window edge, predicted full-shock formation, etc. When
  `phaseScreens` is set, a second page is appended with per-screen
  phase maps, histograms, and amplitude transmission maps.
* **Runtime diagnostics** during the solve — 3×3 PNG dashboards every
  `diagnosticInterval` (default 10) march steps and an end-of-run
  summary report under `params.diagnosticDir` (default
  `./diagnostic_frames`) with Isppa / MI / PNP / PPP cross-sections,
  boundary leakage check, stability curve, harmonics-vs-z, and
  `metrics.json` (max Isppa, MI, peak focal location, etc.).

Configure via `SolverParams`:

```python
params = SolverParams(..., preflightScenario='Bowl R=46 mm, ROC=80 mm',
                      diagnosticInterval=10,
                      diagnosticDir='./run42_frames',
                      preflightDir='./run42_preflight')
angular_spectrum_solve(field, params)
# → ./run42_preflight/preflight.pdf
# → ./run42_frames/frame_NNNN.png + ./run42_frames/summary/
```

Set `preflightDir = diagnosticDir` to co-locate everything in one
folder.

**Opt out** for parameter sweeps or production runs where you don't
need the imagery (and pay no overhead):

```python
params = SolverParams(..., diagnostic=False, preflight=False)
```

Pre-flight is also callable standalone, without running the solve:

```python
from preflight import preflight_report
preflight_report(initial_field, params, output_dir='./preflight',
                 scenario='Quick check')
```

### Time-of-flight extraction

Per-(x, y) TOF tracked at every z step, useful for skull-induced delay
analysis. Sub-sample-accurate matched-filter-parabolic mode requires a
reference pulse and its envelope-peak time:

```python
out = angular_spectrum_solve(field, params,
                             tof_ref_trace=ref_pulse,
                             tof_t_ref_peak_s=t_peak_ref,
                             taxis=taxis)
*_, pax, tof = out  # 8-element return when TOF is enabled
```

Or pass `tof_env_ratio=1.0` for an envelope-based fallback (no reference
needed).

### 2-D solves

`angular_spectrum_solve_2d` propagates a 2-D `(nX, nT)` field. It runs
the 3-D solver with a singleton y axis — exact, not approximate: the only
transverse mode is k_y = 0, which gives the 2-D dispersion relation
k_z = √(k² − k_x²), and the nonlinear/attenuation/phase-screen operators
are dimension-agnostic. All `SolverParams` options apply (set `dY = dX`;
a singleton axis carries no bandwidth so its value is inert), phase
screens may use 1-D `(nX,)` arrays, and outputs come back with the y axis
squeezed out:

```python
from angular_spectrum_solver import angular_spectrum_solve_2d

field2d = np.zeros((nX, nT))          # line source: (x, t)
out, pnp, ppp, pI, pIloss, zaxis, pax = angular_spectrum_solve_2d(
    field2d, params, verbose=False)   # out: (nX, nT), pnp: (nX, nZ), ...
```

Note this is Cartesian 2-D — sources are line sources with cylindrical
spreading, not axisymmetric 3-D. Focal gains and shock formation
distances therefore differ from the equivalent 3-D geometry. The
pre-flight/diagnostic imagery is 3-D-oriented; prefer
`diagnostic=False, preflight=False` for 2-D runs.

### Focused heating with a loss budget (`asm_lean.py`)

`asm_lean.py` is a separate, memory-lean march for strongly focused bowls. It
does not change `angular_spectrum_solver.py`. It evaluates the propagators
inside the step instead of storing them, supports a layered medium along z,
thin spectral filters (a skull), a bowl injected from its curved surface, and
a sub-cycled second-order nonlinear step. Each step returns the energy removed
by absorption, by the nonlinear (shock-capturing) step, by the lateral
low-pass filter, by the boundary layers and by filters, with a closure
residual.

```python
import numpy as np
from asm_lean import (Layer, SpectralFilter, skull_gain_db,
                      design_two_stage, run_amplitude_sweep)

f0, roc = 3e6, 25e-3
z_skull = roc - 5.5e-3
layers = [Layer(0.0, c=1500, rho=1000, beta=3.5, alpha0=0.0),          # water
          Layer(z_skull, c=1540, rho=1040, beta=4.3, alpha0=0.6, y=1)]  # brain
skull = SpectralFilter(z_skull, skull_gain_db(1.9 + 1.29 * 3.0, 1.29, f0))

design = design_two_stage(f0, roc, fnum=1.0, layers=layers, filters=[skull],
                          handoff_before_focus=7e-3, end_after_focus=5e-3,
                          quarter=True)          # one quadrant, 4x fewer samples
print(design.notes)            # grid sizes and a memory estimate
sweep = run_amplitude_sweep(design, focal_pressures=[4e6, 26e6, 60e6],
                            map_dz=0.1e-3,       # full (x, y) heat maps in axial bins
                            richardson=True,     # extrapolate the shock heat in dT
                            out_dir='results/f3_F1')   # one .npz per amplitude
run = np.load(sweep['runs'][1]['path'])
run['stage2__z'], run['stage2__p_pos'], run['stage2__p_neg']   # on-axis peaks
run['stage2__maps__Q_abs'], run['stage2__maps__Q_shock']       # J/m^3, (nX, nY, nbins)
run['Qx__Q']                                                   # extrapolated total heat
run['stage2__closure']
```

Without `out_dir` the runs are returned in memory as nested dicts
(`sweep['runs'][i]['stage2']['Q_abs_xz']` and so on).

Stage 1 marches a coarse grid from the bowl surface to a hand-off plane.
Stage 2 resamples that nonlinear field onto a fine grid through the focus.
`run_two_stage(design, p0, stage2=False)` followed by `export_handoff(...)`
writes the hand-off plane for another solver. Amplitudes are given as the
linear in-situ focal pressure, converted with one linear run of the same
medium. See the module docstring for the definition of the heat maps.

### Nonlinear conventions and heat

All quadratic flux schemes solve `∂p/∂z = N ∂(p²)/∂τ` with
`N = β / (2 ρ₀ c₀³)`. All cubic schemes solve `∂p/∂z = N₃ ∂(p³)/∂τ` with
`N₃ = β₃ / (3 c₀⁵ ρ₀²)` (Zabolotskaya et al., 2004). Versions up to and
including commit `afe57de` applied a smaller coefficient in some schemes
(1/2 for quadratic KT and TVD Rusanov, 1/3 for cubic KT and TVD Rusanov, 2/3
for cubic Rusanov), so nonlinear results from those versions should be
recomputed.

With `useAttenLoss=True` (split-step, `fluxScheme='kt'`), `pIloss` is the
loss of `Σₜ p²` across the attenuation operator. Adding `useShockHeat=True`
includes the loss across the nonlinear step (the energy dissipated at
shocks) and divides by the beam-averaged `k/k_z`. The heat per unit volume
and per pulse is then `pIloss · dT / (ρ₀ c₀ dZ)`.

## Validation

The solver is validated through:

1. **Diffraction**: Baffled-piston and focused-piston benchmarks against Rayleigh-Fresnel and Airy analytical solutions
2. **Attenuation**: Power-law attenuation and Kramers-Kronig dispersion across 0.5-10 MHz
3. **Nonlinearity**: Riemann problem and shock-forming Burgers benchmarks
4. **Boundary treatments**: Cumulative 2.4x reflection reduction
5. **Convergence**: Strang+KT achieves second-order convergence rate
6. **Transcranial**: 1.1% RMS focal-plane agreement with FDTD through *ex vivo* human skull
7. **Bowl transducer**: 2.3% focal-depth agreement with FDTD for TIPS annular array

Run the validation scripts:

```bash
python validate_analytical.py    # Diffraction and nonlinear benchmarks
python validate_solver.py        # Convergence and flux comparison
python validate_boundaries.py   # Boundary treatment tests
python validate_transcranial.py  # Transcranial FDTD comparison
python validate_bowl.py          # Bowl transducer FDTD comparison
```

## Reference

G.F. Pinton, "An Angular Spectrum Method for Nonlinear Propagation in Heterogeneous Tissue with Immersed Sources for Transcranial and Therapeutic Ultrasound," 2026.

## License

Licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) and [NOTICE](NOTICE) files for the full text and the required attribution notice.

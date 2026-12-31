"""Infer a 2D effective-resistivity field eta(x,y) from sparse probe time series.

Seeds a Gaussian magnetic flux structure in a periodic box with an H-shaped
anomalous resistivity profile, generates noisy sparse probe observations of
``[psi, j_z, eta*j_z]``, and recovers the eight H-shape parameters using
multi-start coarse-to-fine damped Gauss-Newton (SOLVAX) with forward-mode AD
through the full RK4 trajectory.

Writes to OUTDIR: ``loss_history.png``, ``probe_fits.png``, ``eta_fields.png``,
``evolution.gif``, and ``effective_resistivity_matching.npz``. Set
``TARGET_NPZ`` to load reference ``probes`` from disk instead of synthetic data.

Runtime: defaults (64 x 64, 1600 RK4 steps) take ~10 min on 4 CPU cores; set
``NX = 24`` for a quick check. Run from the repository root:

    python examples/current_sheet/effective_resistivity_matching.py
"""

import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from solvax import LeastSquaresConfig, LeastSquaresSolution, gauss_newton_least_squares

from mhx.benchmarks.current_sheet import (
    build_h_eta_field,
    decode_h_eta_params,
    gaussian_blob_state,
    h_truth_theta,
    simulate_field_eta_fields,
    simulate_field_eta_observables,
)
from mhx.config import MeshConfig
from mhx.diagnostics import add_probe_noise as add_noise
from mhx.diagnostics import make_full_probe_grid, make_probe_grid
from mhx.equations.reduced_mhd import current_density
from mhx.grids import CartesianGrid
from mhx.plotting import (
    plot_field_pair,
    plot_optimization_loss_curve,
    plot_probe_time_series,
    render_field_comparison_gif,
)

# --- Input parameters ------------------------------------------------------
OUTDIR = Path("outputs/examples/effective_resistivity_matching")
NX = 64  # grid points in x
NY = None  # grid points in y (None: same as NX)
LX = 6.283185307179586  # box length in x (2*pi)
LY = 6.283185307179586  # box length in y (2*pi)
ETA0 = 2.0e-2  # uniform background resistivity
NU = 1.0e-2  # uniform viscosity
BLOB_AMP = 0.6  # initial Gaussian flux amplitude
BLOB_SIGMA = 1.1  # initial Gaussian flux width
DT = 5.0e-3  # time step
T_END = 8.0  # end time of the observation window
N_OBS = 20  # observation intervals
PROBE_STYLE = "full"  # "full" = uniform grid across box; "center" = tight cluster
N_FULL_PROBES = 10  # probes per axis for "full"
PROBE_EXTENT = 4  # half-extent in probe spacings for "center"
H_A = 2.5e-2  # truth H amplitude
H_D = 0.55  # truth H bar half-separation
H_SW = 0.16  # truth H bar width
H_SH = 0.70  # truth H bar half-length
H_SL = 0.65  # truth H crossbar half-length
H_ST = 0.16  # truth H crossbar thickness
NOISE = 1.0e-3  # relative observation noise (0: none, weighted as for 1e-3)
SEED = 0  # RNG seed for observation noise
W_PROBE = 1.0  # weight of probe-data term
REG = 1.0e-3  # width prior weight
OPT_STEPS = 30  # Gauss-Newton step limit on full grid
DAMPING = 1.0e3  # initial Levenberg damping for coarse fits
COARSE_NX = 24  # coarse-grid resolution
COARSE_DT = 2.0e-2  # coarse-grid time step
COARSE_STEPS = 12  # coarse-grid Gauss-Newton step limit
STARTS = (  # A, dx, dy, d, sw, sh, sL, st of each coarse fit
    (1.0e-4, 0.0, 0.0, 0.6, 0.3, 0.3, 0.3, 0.3),
    (1.0e-2, 0.0, 0.0, 0.8, 0.2, 0.5, 0.5, 0.2),
    (2.0e-3, 0.0, 0.0, 0.4, 0.2, 0.5, 0.3, 0.2),
)
TARGET_NPZ = None  # optional NPZ with times/probes reference data

jax.config.update("jax_enable_x64", True)


def theta_from_fit(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.concatenate([ETA0 * x[:1], x[1:3], jnp.exp(x[3:])])


def fit_from_theta(theta: jnp.ndarray) -> jnp.ndarray:
    return jnp.concatenate([theta[:1] / ETA0, theta[1:3], jnp.log(theta[3:])])


def loss_curve(fit: LeastSquaresSolution) -> np.ndarray:
    return 2.0 * np.asarray(fit.history.cost)[: int(fit.steps) + 1]


# --- Run -------------------------------------------------------------------
OUTDIR.mkdir(parents=True, exist_ok=True)
ny = NX if NY is None else NY
grid = CartesianGrid.from_mesh_config(
    MeshConfig(shape=(NX, ny), lower=(0.0, 0.0), upper=(LX, LY))
)
mesh, lengths = grid.mesh(), grid.lengths
sigma_min = 0.5 * min(grid.spacing)
steps_per_obs = max(1, int(round((T_END / N_OBS) / DT)))
times = DT * steps_per_obs * np.arange(N_OBS + 1)
det_center = (0.5 * LX, 0.5 * LY)
probe_xy = (
    make_full_probe_grid(grid, N_FULL_PROBES)
    if PROBE_STYLE == "full"
    else make_probe_grid(det_center, grid, extent=PROBE_EXTENT)
)
center_probe = int(jnp.argmin(jnp.sum((probe_xy - jnp.asarray(det_center)) ** 2, axis=-1)))
initial_state = gaussian_blob_state(grid, BLOB_AMP, BLOB_SIGMA, det_center)
psi0, omega0 = initial_state.psi, initial_state.omega

print("=== Effective resistivity eta(x,y) inversion (H-shaped region) ===")
print(
    f"grid {grid.shape}, center ({det_center[0]:.4f}, {det_center[1]:.4f}), "
    f"{probe_xy.shape[0]} probes, {N_OBS} obs intervals, "
    f"{steps_per_obs} RK4 steps each, actual t_end = {times[-1]:.3f}",
    flush=True,
)

sim_jit = jax.jit(
    partial(
        simulate_field_eta_observables,
        viscosity=NU,
        lengths=lengths,
        dt=DT,
        steps_per_obs=steps_per_obs,
        num_obs=N_OBS,
        probe_xy=probe_xy,
        psi0=psi0,
        omega0=omega0,
    )
)

theta_true = h_truth_theta(H_A, H_D, H_SW, H_SH, H_SL, H_ST)
theta_uniform = theta_true.at[0].set(0.0)

t0 = time.perf_counter()
if TARGET_NPZ is not None:
    probes_obs = jnp.asarray(np.load(TARGET_NPZ)["probes"], dtype=jnp.float64)
    probes_sigma = (NOISE or 1.0e-3) * jnp.maximum(jnp.std(probes_obs, axis=(0, 1)), 1.0e-12)
    print(f"loaded reference from {TARGET_NPZ}")
else:
    eta_true_field = build_h_eta_field(theta_true, mesh, lengths, det_center, ETA0, sigma_min)
    probes_clean = jax.block_until_ready(sim_jit(eta_true_field))
    probes_obs, probes_clean, probes_sigma = add_noise(probes_clean, NOISE, SEED)
    print(
        f"reference observations ({time.perf_counter() - t0:.1f} s incl. compile): "
        f"probes shape {tuple(probes_obs.shape)}, sigma = {np.asarray(probes_sigma)}",
        flush=True,
    )


def make_fit(
    nx: int, ny_fit: int, dt: float, max_steps: int, damping: float
) -> tuple[Callable, Callable]:
    fit_grid = CartesianGrid.from_mesh_config(
        MeshConfig(shape=(nx, ny_fit), lower=(0.0, 0.0), upper=(LX, LY))
    )
    start = gaussian_blob_state(fit_grid, BLOB_AMP, BLOB_SIGMA, det_center)
    shortest = 0.5 * min(fit_grid.spacing)
    fit_mesh = fit_grid.mesh()
    fit_steps = max(1, int(round(T_END / N_OBS / dt)))

    def residual(x: jnp.ndarray) -> jnp.ndarray:
        th = theta_from_fit(x)
        eta_f = build_h_eta_field(th, fit_mesh, lengths, det_center, ETA0, shortest)
        sim = simulate_field_eta_observables(
            eta_f, NU, lengths, dt, fit_steps, N_OBS, probe_xy, start.psi, start.omega
        )
        diff = (sim - probes_obs) / probes_sigma[None, None, :]
        widths = jnp.stack([jnp.clip(th[i], min=shortest) for i in (4, 5, 6, 7)])
        return jnp.concatenate(
            [jnp.sqrt(W_PROBE / diff.size) * diff.ravel(), jnp.sqrt(REG) * (widths - 0.3) / 0.3]
        )

    @jax.custom_jvp
    def fit_residual(x: jnp.ndarray) -> jnp.ndarray:
        return residual(x)

    @fit_residual.defjvp
    def fit_residual_jvp(primals: tuple, tangents: tuple) -> tuple[jnp.ndarray, jnp.ndarray]:
        return residual(primals[0]), jax.jacfwd(residual)(primals[0]) @ tangents[0]

    def lengths_in_box(x: jnp.ndarray) -> jnp.ndarray:
        bars = jnp.exp(x[3:])
        return jnp.all((bars >= shortest) & (bars <= 0.5 * min(lengths)))

    config = LeastSquaresConfig(
        atol=1.0e-3, max_steps=max_steps, initial_damping=damping, linear_rtol=1.0e-10,
        linear_max_steps=50,
    )
    return residual, jax.jit(
        partial(gauss_newton_least_squares, fit_residual, config=config, admissible=lengths_in_box)
    )


t0 = time.perf_counter()
_, coarse_solve = make_fit(
    min(COARSE_NX, NX), min(COARSE_NX, ny), max(COARSE_DT, DT), COARSE_STEPS, DAMPING
)
coarse_fits = []
for start in STARTS:
    fit = coarse_solve(fit_from_theta(jnp.asarray(start, dtype=jnp.float64)))
    coarse_fits.append(fit)
    print(
        f"coarse start {len(coarse_fits)}: loss {2.0 * float(fit.cost):.4e} "
        f"after {int(fit.steps)} steps | {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
best = min(coarse_fits, key=lambda item: float(item.cost))

residual, solve = make_fit(NX, ny, DT, OPT_STEPS, 1.0)
fit = solve(best.x)
theta = theta_from_fit(fit.x)
loss_history = loss_curve(fit)
misfit = float(jnp.sum(residual(fit.x)[:-4] ** 2)) / W_PROBE
print(
    f"full grid: misfit {misfit:.4f} per reading after {int(fit.steps)} steps, "
    f"converged: {bool(fit.converged)} | {time.perf_counter() - t0:.1f} s",
    flush=True,
)
if NOISE > 0.0 and not 0.8 < misfit < 1.2:
    print("WARNING: misfit is not near 1 (noise level); try other STARTS.")

jacobian = jax.jit(jax.jacfwd(residual))(fit.x)
covariance = jnp.linalg.inv(probes_obs.size * jacobian.T @ jacobian)
theta_error = jnp.sqrt(jnp.diag(covariance)) * jnp.concatenate(
    [jnp.asarray([ETA0, 1.0, 1.0]), theta[3:]]
)

eta_true_field = build_h_eta_field(theta_true, mesh, lengths, det_center, ETA0, sigma_min)
eta_opt_field = build_h_eta_field(theta, mesh, lengths, det_center, ETA0, sigma_min)
eta_uniform_field = build_h_eta_field(theta_uniform, mesh, lengths, det_center, ETA0, sigma_min)
probes_opt = jnp.asarray(jax.block_until_ready(sim_jit(eta_opt_field)))
probes_uniform = jnp.asarray(jax.block_until_ready(sim_jit(eta_uniform_field)))

# --- Results ---------------------------------------------------------------
bump_true = np.asarray(eta_true_field) - ETA0
bump_opt = np.asarray(eta_opt_field) - ETA0
correlation = float(np.corrcoef(bump_true.ravel(), bump_opt.ravel())[0, 1])
bump_rel_l2 = float(np.linalg.norm(bump_opt - bump_true) / max(np.linalg.norm(bump_true), 1.0e-12))
p_true = decode_h_eta_params(theta_true, det_center, lengths)
p_opt = decode_h_eta_params(theta, det_center, lengths)
print("\n--- verification ---")
print(f"H correlation (eta - eta0): {correlation:.4f}, relative L2 error: {bump_rel_l2:.3e}")
for (key, value), error in zip(p_true.items(), theta_error, strict=True):
    print(f"  {key:>4s}: true={value:+.4e}  recovered={p_opt[key]:+.4e} +/- {float(error):.1e}")
for name, probes in (
    ("target", probes_obs),
    ("uniform", probes_uniform),
    ("optimized", probes_opt),
):
    center_val = float(np.asarray(probes)[-1, center_probe, 1])
    print(f"j_z at center probe, final time: {name} = {center_val:.4e}")

curves = [
    (loss_curve(cf), "o--", f"{COARSE_NX}^2, start {i}") for i, cf in enumerate(coarse_fits, 1)
]
curves.append((loss_history, "ks-", f"{NX}^2, from the best start"))
plot_optimization_loss_curve(
    curves, OUTDIR / "loss_history.png", xlabel="Gauss-Newton step", ylabel="loss",
    title="Effective resistivity inversion: loss history", reference_level=1.0,
)
probe_diff_rms = jnp.sqrt(jnp.mean((probes_opt[..., 1] - probes_uniform[..., 1]) ** 2, axis=0))
probe_indices = list(np.asarray(jnp.argsort(-probe_diff_rms))[:4])
print(f"top-4 probes by |j_z(optimized) - j_z(uniform)|: {probe_indices}")
plot_probe_time_series(
    times, np.asarray(probes_obs), np.asarray(probes_uniform), np.asarray(probes_opt),
    probe_indices, OUTDIR / "probe_fits.png",
)
vmax_eta = max(float(np.max(np.asarray(eta_true_field))), float(np.max(np.asarray(eta_opt_field))))
plot_field_pair(
    np.asarray(eta_true_field), np.asarray(eta_opt_field),
    left_title="truth eta(x,y): H-shaped anomaly",
    right_title=f"recovered eta(x,y)  (corr {correlation:.3f})",
    extent=(0.0, LX, 0.0, LY), path=OUTDIR / "eta_fields.png",
    vmin=ETA0, vmax=vmax_eta, colorbar_label=r"$\eta$",
)

jz_stacks = [
    np.asarray(
        [
            np.asarray(current_density(frame, lengths=lengths))
            for frame in np.asarray(
                simulate_field_eta_fields(ef, NU, lengths, DT, steps_per_obs, N_OBS, psi0, omega0)
            )
        ]
    )
    for ef in (eta_true_field, eta_uniform_field, eta_opt_field)
]
jz_target, jz_uniform, jz_optimized = jz_stacks
gif_path = render_field_comparison_gif(
    [("target", jz_target), ("uniform eta", jz_uniform), ("optimized eta", jz_optimized)],
    times, lengths, OUTDIR / "evolution.gif",
)
npz_path = OUTDIR / "effective_resistivity_matching.npz"
np.savez_compressed(
    npz_path, times=times, theta_true=np.asarray(theta_true), theta_recovered=np.asarray(theta),
    theta_error=np.asarray(theta_error), loss_history=loss_history,
    probes_obs=np.asarray(probes_obs), probes_uniform=np.asarray(probes_uniform),
    probes_optimized=np.asarray(probes_opt), eta_true=np.asarray(eta_true_field),
    eta_optimized=np.asarray(eta_opt_field), jz_target=jz_target, jz_uniform=jz_uniform,
    jz_optimized=jz_optimized,
)
print(f"\nSaved figures, {gif_path}, and {npz_path}")

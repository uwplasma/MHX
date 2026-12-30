"""Pre-test: does the large-Delta' double-Harris tearing mode collapse into a Sweet-Parker sheet?

Evolves a periodic double-Harris sheet (Waelbroeck 1993; Loureiro et al. 2005)
in chunks, measures the left sheet at every saved time with
:func:`mhx.diagnostics.measure_sweet_parker_sheet`, assesses X-point collapse
and steady-window Sweet-Parker ratios with
:func:`mhx.diagnostics.assess_sweet_parker_collapse`, and writes
``histories.npz``, ``snapshots.npz``, ``histories.png``,
``current_snapshots.png``, ``domain.gif``, and ``summary.json`` to ``OUTDIR``.

Set ``SAP = True`` to stop ``SAP_BUFFER`` time units after the clean collapse
phase ends, ``DEVICES = N`` to shard the ``x`` axis across ``N`` GPUs, or
``REPLOT = Path(...)`` to re-assess and re-plot a finished run without
re-simulating. Edit the constants below, then run from the repository root::

    python examples/sweet_parker/collapse_check.py
"""

import json
import math
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from mhx.config import MeshConfig  # noqa: E402
from mhx.diagnostics import (  # noqa: E402
    SWEET_PARKER_HISTORY_KEYS as HISTORY_KEYS,
)
from mhx.diagnostics import (  # noqa: E402
    X_POINT_FLATTENING_FRACTION,
    assess_sweet_parker_collapse,
    centring_shift,
    measure_sweet_parker_sheet,
    print_sweet_parker_verdict,
    replot_sweet_parker_collapse,
)
from mhx.equations.reduced_mhd import current_density, reduced_mhd_rhs  # noqa: E402
from mhx.grids import CartesianGrid  # noqa: E402
from mhx.parallel import make_spatial_sharding, shard_state  # noqa: E402
from mhx.physics import PeriodicDoubleHarrisEquilibrium  # noqa: E402
from mhx.plotting import (  # noqa: E402
    plot_sweet_parker_histories,
    plot_sweet_parker_snapshots,
    write_sweet_parker_domain_gif,
)
from mhx.state import ReducedMHDParams, ReducedMHDState  # noqa: E402
from mhx.time_integrators import evolve_rk4  # noqa: E402

# --- Input parameters ------------------------------------------------------
OUTDIR = Path("outputs/sweet_parker/collapse_check")  # where the run is written
REPLOT = None  # finished run folder to re-assess/re-plot without simulating
NX = 3072  # grid points in x
NY = 384  # grid points in y
LX = 25.132741228718345  # box length in x (8*pi)
LY = 12.566370614359172  # box length in y (4*pi)
WIDTH = 0.5  # Harris half-width a
ETA = 2.0e-3  # resistivity
PM = 1.0  # magnetic Prandtl number nu/eta
SEED = 1.0e-3  # seed flux amplitude
MODE_Y = 1  # seeded mode number in y
HOLD_EQUILIBRIUM = False  # replace eta*lap(psi) with eta*lap(psi - psi_eq)
T_END = 300.0  # end time
SAVE_INTERVAL = 0.5  # time between measurements
CFL = 0.25  # dt = CFL * min(dx, dy)
DEVICES = 1  # GPUs to split the x axis across (NX % DEVICES == 0)
SAP = False  # stop after clean collapse phase ends (+ SAP_BUFFER)
SAP_BUFFER = 10.0  # time run past phase end with SAP
SNAPSHOTS = 8  # number of j_z snapshots in current_snapshots.png
GIF_INTERVAL = 1.0  # time between GIF frames (0 disables)
GIF_MAX_POINTS = 384

# --- Run -------------------------------------------------------------------
if REPLOT is not None:
    summary = replot_sweet_parker_collapse(REPLOT)
else:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(NX, NY), upper=(LX, LY)))
    dx, dy = grid.spacing
    lengths = grid.lengths
    viscosity = PM * ETA
    ka = 2.0 * math.pi * MODE_Y * WIDTH / LY
    delta_prime_a = 2.0 * (1.0 / ka - ka)
    sheet_separation = 0.5 * LX

    dt_advective = CFL * min(dx, dy)
    dt_diffusive = 2.0 / (max(ETA, viscosity) * ((math.pi / dx) ** 2 + (math.pi / dy) ** 2))
    dt_limit = "diffusive" if dt_diffusive < dt_advective else "advective"
    save_every = max(1, math.ceil(SAVE_INTERVAL / min(dt_advective, dt_diffusive)))
    dt = SAVE_INTERVAL / save_every
    n_saves = max(1, round(T_END / SAVE_INTERVAL))
    print(
        f"[collapse] grid={NX}x{NY} L=({LX:.3f},{LY:.3f}) a={WIDTH} "
        f"ka={ka:.3f} Delta'a={delta_prime_a:.2f} eta={ETA:g} nu={viscosity:g} "
        f"hold_equilibrium={HOLD_EQUILIBRIUM} dt={dt:.3e} ({dt_limit} limit) "
        f"steps={n_saves * save_every} devices={DEVICES} sap={SAP}"
    )
    print(f"[collapse] JAX devices: {jax.devices()}")

    equilibrium = PeriodicDoubleHarrisEquilibrium(width=WIDTH, amplitude=1.0)
    state = PeriodicDoubleHarrisEquilibrium(
        width=WIDTH, amplitude=1.0, perturbation_amplitude=SEED, perturbation_mode=(0, MODE_Y),
    ).initial_state(grid)
    params = ReducedMHDParams(resistivity=ETA, viscosity=viscosity)
    equilibrium_source = ETA * current_density(equilibrium.initial_state(grid).psi, lengths=lengths)
    if DEVICES > 1:
        sharding = make_spatial_sharding((NX, NY), DEVICES)
        state = shard_state(state, sharding)
        equilibrium_source = jax.device_put(equilibrium_source, sharding.fields)

    @jax.jit
    def advance(current_state: ReducedMHDState, source: jax.Array) -> ReducedMHDState:
        def rhs(rhs_state: ReducedMHDState) -> ReducedMHDState:
            tendency = reduced_mhd_rhs(rhs_state, params, lengths=lengths, dealiasing="two_thirds")
            return tendency._replace(psi=tendency.psi + source) if HOLD_EQUILIBRIUM else tendency

        trajectory = evolve_rk4(current_state, rhs, dt=dt, steps=save_every, save_every=save_every)
        return jax.tree.map(lambda field: field[-1], trajectory.states)

    sheet_x = 0.25 * LX
    snapshot_indices = set(np.linspace(0, n_saves, SNAPSHOTS).round().astype(int).tolist())
    times: list[float] = []
    history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}
    snapshot_times: list[float] = []
    snapshots: list[np.ndarray] = []
    gif_stride = round(GIF_INTERVAL / SAVE_INTERVAL) if GIF_INTERVAL > 0 else 0
    gif_steps = (max(1, NX // GIF_MAX_POINTS), max(1, NY // GIF_MAX_POINTS))
    gif_frames: list[tuple[float, np.ndarray, np.ndarray]] = []
    wall_start = time.perf_counter()
    reference_current, max_angle_since_onset = math.inf, 0.0
    onset, phase_end_time, stopped_early = False, None, False

    print("[collapse] compiling and running the first save interval...", flush=True)
    for index in range(n_saves + 1):
        if index > 0:
            state = advance(state, equilibrium_source)
            if index == 1:
                jax.block_until_ready(state)
                print(
                    f"[collapse] first interval done (incl. compile) in "
                    f"{time.perf_counter() - wall_start:.1f}s",
                    flush=True,
                )
        t = index * SAVE_INTERVAL
        psi, omega = np.asarray(state.psi), np.asarray(state.omega)
        if not (np.all(np.isfinite(psi)) and np.all(np.isfinite(omega))):
            print(f"[collapse] non-finite fields at t={t:.2f}; stopping")
            break
        times.append(t)
        try:
            values = measure_sweet_parker_sheet(
                psi, omega, lengths=lengths, resistivity=ETA, sheet_x=sheet_x
            ).as_dict()
        except ValueError as error:
            print(f"[collapse] t={t:.2f}: measurement failed ({error})")
            values = {}
        for key in HISTORY_KEYS:
            history[key].append(float(values.get(key, np.nan)))
        wants_snapshot = index in snapshot_indices
        wants_gif = bool(gif_stride) and index % gif_stride == 0
        if wants_snapshot or wants_gif:
            shift = centring_shift(history["x_point_y"][-1], NY, dy)
            current_field = np.roll(
                np.asarray(current_density(state.psi, lengths=lengths), np.float32), shift, axis=1
            )
            if wants_snapshot:
                snapshot_times.append(t)
                snapshots.append(current_field)
            if wants_gif:
                sx, sy = gif_steps
                gif_frames.append(
                    (
                        t,
                        current_field[::sx, ::sy].astype(np.float16),
                        np.roll(psi, shift, axis=1)[::sx, ::sy].astype(np.float16),
                    )
                )
        if index % 20 == 0:
            print(
                f"[collapse] t={t:7.2f} |j_X|={abs(history['current_x'][-1]):.3f} "
                f"delta={history['delta'][-1]:.4f} L_j={history['length_current'][-1]:.3f} "
                f"E*={history['normalized_rate'][-1]:.3e} "
                f"angle={history['opening_angle_deg'][-1]:.1f}deg "
                f"nX={history['sheet_x_point_count'][-1]:.0f} "
                f"W/sep={history['island_width'][-1] / sheet_separation:.3f} "
                f"wall={time.perf_counter() - wall_start:.0f}s"
            )
        current_now = abs(history["current_x"][-1])
        if np.isfinite(current_now):
            if not onset:
                reference_current = min(reference_current, current_now)
                onset = current_now >= 1.5 * reference_current
            if onset and phase_end_time is None:
                max_angle_since_onset = max(
                    max_angle_since_onset, np.nan_to_num(history["opening_angle_deg"][-1])
                )
                if (
                    history["opening_angle_deg"][-1]
                    < X_POINT_FLATTENING_FRACTION * max_angle_since_onset
                    or history["sheet_x_point_count"][-1] > 1
                    or not history["island_width"][-1] <= 0.5 * sheet_separation
                    or current_now < 1.5 * reference_current
                ):
                    phase_end_time = t
                    print(f"[collapse] clean collapse phase ended at t={t:.2f}")
        if SAP and phase_end_time is not None and t >= phase_end_time + SAP_BUFFER:
            print(f"[collapse] SAP: stopping at t={t:.2f}")
            stopped_early = True
            break

    if stopped_early and (not snapshot_times or snapshot_times[-1] != times[-1]):
        shift = centring_shift(history["x_point_y"][-1], NY, dy)
        snapshot_times.append(times[-1])
        snapshots.append(
            np.roll(
                np.asarray(current_density(state.psi, lengths=lengths), np.float32), shift, axis=1
            )
        )

    # --- Results -----------------------------------------------------------
    t_arr = np.asarray(times)
    h = {key: np.asarray(values) for key, values in history.items()}
    summary = assess_sweet_parker_collapse(
        t_arr, h, resistivity=ETA, viscosity=viscosity, sheet_separation=sheet_separation,
    )
    summary.update(
        {
            "grid": [NX, NY], "lengths": list(lengths), "width": WIDTH, "ka": ka,
            "delta_prime_a": delta_prime_a, "resistivity": ETA, "viscosity": viscosity,
            "seed": SEED, "hold_equilibrium": HOLD_EQUILIBRIUM, "cfl": CFL, "devices": DEVICES,
            "sap": SAP, "stopped_early": stopped_early, "sheet_separation": sheet_separation,
            "dt": dt, "t_final": float(t_arr[-1]), "wall_seconds": time.perf_counter() - wall_start,
        }
    )
    np.savez(OUTDIR / "histories.npz", times=t_arr, **h)
    np.savez_compressed(
        OUTDIR / "snapshots.npz", times=np.asarray(snapshot_times),
        current=np.asarray(snapshots), lengths=np.asarray(lengths), centred=np.asarray(True),
    )
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_sweet_parker_histories(t_arr, h, summary, OUTDIR / "histories.png")
    plot_sweet_parker_snapshots(
        snapshot_times, snapshots, lengths, sheet_x, OUTDIR / "current_snapshots.png", centred=True,
    )
    write_sweet_parker_domain_gif(gif_frames, lengths, OUTDIR / "domain.gif")
    print(f"[collapse] total wall time {summary['wall_seconds']:.1f}s")
    print_sweet_parker_verdict(summary, OUTDIR)

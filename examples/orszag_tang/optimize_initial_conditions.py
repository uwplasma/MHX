"""Recover Orszag--Tang initial-condition parameters by reverse-mode autodiff.

Recovers the four parameters (p0, p1, p2, p3) of a modified Orszag--Tang
initial condition by differentiating checkpointed RK4 reduced-MHD evolution end
to end and minimizing MSE against a synthetic target with L-BFGS (optax).
Writes the loss curve, a target-vs-baseline evolution GIF, an optimization GIF,
and optional 1D parameter scans (SCAN_ETA, SCAN_P1..SCAN_P4).

Defaults (64 x 64) take a few minutes on a laptop CPU; set ``RESOLUTION = 32``
for a quick look. Needs optax. Run from the repository root:

    python examples/orszag_tang/optimize_initial_conditions.py
"""

import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array

from mhx.benchmarks.orszag_tang import (
    modified_orszag_tang_initial_state,
    run_orszag_tang_parameter_scan,
)
from mhx.config import MeshConfig
from mhx.diagnostics import print_parameter_scan_table
from mhx.equations.reduced_mhd import reduced_mhd_rhs
from mhx.grids import CartesianGrid
from mhx.plotting import (
    plot_optimization_loss_curve,
    plot_parameter_scan,
    render_side_by_side_vorticity_gif,
)
from mhx.state import ReducedMHDParams, ReducedMHDState
from mhx.time_integrators import advance_rk4

jax.config.update("jax_enable_x64", True)

# --- Input parameters ------------------------------------------------------
OUTDIR = Path("outputs/examples/orszag_tang_ic_opt")
P0 = 1.5  # true value of parameter p0
P1 = 0.8  # true value of parameter p1
P2 = 1.2  # true value of parameter p2
P3 = 0.5  # true value of parameter p3
NX = 64  # grid points in x
NY = 64  # grid points in y
RESOLUTION = None  # if set, overrides both NX and NY
DOMAIN_SIZE = 10.0  # box side
ETA = 1.0e-3  # magnetic resistivity
NU = 1.0e-3  # kinematic viscosity
DT = 0.01  # time step
T_END = 1.0  # end time of the simulation
OPT_STEPS = 20  # number of L-BFGS iterations
LBFGS_MEMORY_SIZE = 10  # L-BFGS history size
SCAN_ETA = False  # sweep eta
SCAN_P1 = False  # sweep p0 (theta[0], labelled p1)
SCAN_P2 = False  # sweep p1 (theta[1], labelled p2)
SCAN_P3 = False  # sweep p2 (theta[2], labelled p3)
SCAN_P4 = False  # sweep p3 (theta[3], labelled p4)
SCAN_POINTS = 21  # points per parameter scan
SCAN_RELATIVE_RANGE = 0.5  # scan range as a fraction around true value


@partial(jax.jit, static_argnums=(2, 3, 4))
def run_block(
    state: ReducedMHDState,
    params: ReducedMHDParams,
    grid_lengths: tuple[float, float],
    dt: float,
    steps: int,
) -> ReducedMHDState:
    """Run ``steps`` checkpointed RK4 steps to bound reverse-mode memory."""
    return advance_rk4(
        state, lambda s: reduced_mhd_rhs(s, params, lengths=grid_lengths),
        dt=dt, steps=steps, checkpoint=True,
    )


def evolve_system(theta: Array, active_params: ReducedMHDParams) -> ReducedMHDState:
    state = modified_orszag_tang_initial_state(theta, grid)
    for _ in range(num_blocks):
        state = run_block(state, active_params, grid.lengths, DT, steps_per_block)
    return state


def simulate_and_track_history(theta: Array) -> tuple[ReducedMHDState, list[np.ndarray]]:
    state = modified_orszag_tang_initial_state(theta, grid)
    history = [np.array(state.omega)]
    for _ in range(num_blocks):
        state = run_block(state, params, grid.lengths, DT, steps_per_block)
        history.append(np.array(state.omega))
    return state, history


def loss_fn(theta: Array, target_state: ReducedMHDState) -> tuple[Array, ReducedMHDState]:
    current_state = evolve_system(theta, params)
    loss = jnp.mean((current_state.psi - target_state.psi) ** 2) + jnp.mean(
        (current_state.omega - target_state.omega) ** 2
    )
    return loss, current_state


# --- Run -------------------------------------------------------------------
OUTDIR.mkdir(parents=True, exist_ok=True)
nx, ny = (NX, NY) if RESOLUTION is None else (RESOLUTION, RESOLUTION)
grid = CartesianGrid.from_mesh_config(
    MeshConfig(shape=(nx, ny), lower=(0.0, 0.0), upper=(DOMAIN_SIZE, DOMAIN_SIZE))
)
steps_per_block = max(1, int(0.1 / DT))
num_blocks = int(round(T_END / (DT * steps_per_block)))
params = ReducedMHDParams(resistivity=ETA, viscosity=NU)
true_theta = jnp.array([P0, P1, P2, P3])

print("=== Initial-condition optimization in MHX ===")
print(
    f"grid {nx}x{ny}, domain {DOMAIN_SIZE:g}, eta={ETA:g}, nu={NU:g}, dt={DT:g}, "
    f"t_end={T_END:g} ({num_blocks} blocks of {steps_per_block} steps)"
)
print(
    f"true theta = {[P0, P1, P2, P3]}, {OPT_STEPS} L-BFGS steps; devices: {jax.devices()}",
    flush=True,
)

initial_state = modified_orszag_tang_initial_state(true_theta, grid)
compile_start = time.perf_counter()
run_block.lower(initial_state, params, grid.lengths, DT, steps_per_block).compile()
integration_compile_seconds = time.perf_counter() - compile_start

integration_start = time.perf_counter()
target_state, target_history = simulate_and_track_history(true_theta)
init_theta = jnp.array([1.0, 1.0, 1.0, 1.0])
_, default_history = simulate_and_track_history(init_theta)
integration_run_seconds = time.perf_counter() - integration_start

render_side_by_side_vorticity_gif(
    target_history, default_history, DOMAIN_SIZE, OUTDIR / "time_evolution_comparison.gif",
    left_title="True Simulation (Target)",
    left_title_fn=lambda i, n: f"True Simulation Target (Time: {i / max(1, n - 1) * 100:.0f}%)",
    right_title_fn=lambda i, n: f"Baseline Simulation (Time: {i / max(1, n - 1) * 100:.0f}%)",
    fps=15,
)

scan_specs = [("eta", None, ETA), ("p1", 0, P0), ("p2", 1, P1), ("p3", 2, P2), ("p4", 3, P3)]
enabled_scans = {"eta": SCAN_ETA, "p1": SCAN_P1, "p2": SCAN_P2, "p3": SCAN_P3, "p4": SCAN_P4}
scan_results: dict[str, dict[str, np.ndarray]] = {}
if any(enabled_scans.values()):
    print("\n=== Running parameter scans (loss vs parameter) ===")
    for name, theta_index, true_value in scan_specs:
        if not enabled_scans[name]:
            continue
        t_scan = time.perf_counter()
        values, losses = run_orszag_tang_parameter_scan(
            theta_index, true_value, evolve_system, params, target_state, true_theta,
            SCAN_POINTS, SCAN_RELATIVE_RANGE,
        )
        integration_run_seconds += time.perf_counter() - t_scan
        print_parameter_scan_table(name, values, losses, true_value)
        plot_parameter_scan(name, values, losses, OUTDIR)
        scan_results[name] = {"values": values, "losses": losses}
    np.savez(
        OUTDIR / "scan_results.npz",
        **{f"{k}_values": v["values"] for k, v in scan_results.items()},
        **{f"{k}_losses": v["losses"] for k, v in scan_results.items()},
    )

optimizer = optax.lbfgs(memory_size=LBFGS_MEMORY_SIZE)
opt_state = optimizer.init(init_theta)


@jax.jit
def step(theta, active_opt_state, target):
    (loss_val, current_state), grads = jax.value_and_grad(loss_fn, has_aux=True)(theta, target)
    updates, active_opt_state = optimizer.update(
        grads, active_opt_state, theta, value=loss_val, grad=grads,
        value_fn=lambda t: loss_fn(t, target)[0],
    )
    return optax.apply_updates(theta, updates), active_opt_state, loss_val, current_state


compile_start = time.perf_counter()
step_executable = step.lower(init_theta, opt_state, initial_state).compile()
compile_seconds = integration_compile_seconds + time.perf_counter() - compile_start
print(f"Compile time: {compile_seconds:.3f} s", flush=True)

theta = init_theta
loss_history, omega_history = [], []
optimizer_run_start = time.perf_counter()
for i in range(1, OPT_STEPS + 1):
    t0 = time.perf_counter()
    theta, opt_state, loss_val, current_state = step_executable(theta, opt_state, target_state)
    theta.block_until_ready()
    loss_history.append(float(loss_val))
    omega_history.append(np.array(current_state.omega))
    if i % max(1, OPT_STEPS // 10) == 0 or i == 1:
        print(
            f"Step {i:03d} | Loss: {loss_val:.6e} | Params: {[f'{p:.4f}' for p in theta]} "
            f"| Time: {time.perf_counter() - t0:.3f}s",
            flush=True,
        )
print(f"Run time: {integration_run_seconds + time.perf_counter() - optimizer_run_start:.3f} s")

# --- Results ---------------------------------------------------------------
print("\n=== Optimization completed ===")
print(
    f"recovered theta = {[round(float(p), 4) for p in theta]} "
    f"(true {[P0, P1, P2, P3]}), final loss = {loss_history[-1]:.3e}"
)
plot_optimization_loss_curve(
    [(np.asarray(loss_history), "-", "")],
    OUTDIR / "initial_condition_opt_loss.png",
    xlabel="Optimization Step", ylabel="MSE Loss",
    title="Optimization of Modified Orszag-Tang Initial Conditions",
)
render_side_by_side_vorticity_gif(
    np.array(target_state.omega), omega_history, DOMAIN_SIZE, OUTDIR / "optimization_process.gif",
    left_title="True Evolved State (Target)",
    right_title_fn=lambda i, _n: f"Optimization Step {i + 1}",
    fps=10,
)

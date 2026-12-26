"""Independent reduced-MHD ensembles on one or more JAX processes."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec
from rich.console import Console
from rich.table import Table
from solvax import shard_batch

from mhx.diagnostics import total_energy
from mhx.equations.reduced_mhd import reduced_mhd_rhs_spectral
from mhx.grids import CartesianGrid
from mhx.io import write_reduced_mhd_trajectory_npz
from mhx.parallel import make_device_mesh
from mhx.physics import Equilibrium
from mhx.run_loop import run_chunks, stack_states
from mhx.state import ReducedMHDParams, ReducedMHDState, ReducedMHDTrajectory
from mhx.time_integrators import advance_rk4

if TYPE_CHECKING:
    from mhx.simulation import Simulation


def _host_array(array: jax.Array) -> np.ndarray:
    """Gather a global JAX array when a result spans several processes."""
    if array.is_fully_addressable:
        return np.asarray(array)
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def component_record(component: object) -> dict[str, object]:
    """Return the name and parameters of an equilibrium or a physics term for JSON."""
    values = (
        {item.name: getattr(component, item.name) for item in fields(component)}
        if is_dataclass(component)
        else {}
    )
    return {
        "name": getattr(component, "name", type(component).__name__),
        "parameters": {
            key: value if isinstance(value, (int, float, str, list, tuple)) else repr(value)
            for key, value in values.items()
        },
    }


@dataclass(frozen=True)
class EnsembleResult:
    """Trajectories and timings for an independent simulation ensemble.

    The leading field axis selects the case; the next axis selects saved time.
    ``finite`` is false for each case whose saved fields or final energy
    are not finite.
    """

    trajectory: ReducedMHDTrajectory
    finite: np.ndarray
    grid: CartesianGrid
    config: dict[str, object]
    compile_seconds: float
    run_seconds: float
    device_count: int

    @property
    def case_count(self) -> int:
        """Return the number of independent simulations."""
        return int(self.trajectory.states.psi.shape[0])

    @property
    def final_states(self) -> ReducedMHDState:
        """Return the final magnetic flux and vorticity for every case."""
        return ReducedMHDState(
            psi=self.trajectory.states.psi[:, -1],
            omega=self.trajectory.states.omega[:, -1],
        )

    def print_summary(self, *, console: Console | None = None) -> None:
        """Print ensemble size, timing, and throughput."""
        output = console or Console()
        table = Table(title="MHX ensemble", show_header=False)
        table.add_column("Quantity", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Cases", str(self.case_count))
        table.add_row("Devices", str(self.device_count))
        table.add_row("Compile time", f"{self.compile_seconds:.3f} s")
        table.add_row("Run time", f"{self.run_seconds:.3f} s")
        table.add_row("Throughput", f"{self.case_count / self.run_seconds:.2f} cases/s")
        output.print(table)

    def save(self, path: str | Path) -> Path:
        """Save each case as one standard MHX trajectory file."""
        output = Path(path)
        psi = _host_array(self.trajectory.states.psi)
        omega = _host_array(self.trajectory.states.omega)
        times = _host_array(self.trajectory.times)
        if jax.process_index() != 0:
            return output
        output.mkdir(parents=True, exist_ok=True)
        for case in range(self.case_count):
            trajectory = ReducedMHDTrajectory(
                times=times,
                states=ReducedMHDState(psi=psi[case], omega=omega[case]),
            )
            write_reduced_mhd_trajectory_npz(
                output / f"case_{case:03d}.npz",
                trajectory=trajectory,
                config={
                    **{key: value for key, value in self.config.items() if key != "equilibria"},
                    "equilibrium": self.config["equilibria"][case],
                    "case": case,
                },
                diagnostics={"case": case, "finite": bool(self.finite[case])},
            )
        return output

    def plot(self, path: str | Path) -> Path:
        """Plot the final magnetic flux for up to eight ensemble cases."""
        import matplotlib.pyplot as plt

        output = Path(path)
        final_flux = _host_array(self.final_states.psi)
        if jax.process_index() != 0:
            return output
        output.parent.mkdir(parents=True, exist_ok=True)

        shown_cases = min(self.case_count, 8)
        columns = min(shown_cases, 4)
        rows = math.ceil(shown_cases / columns)
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(3.2 * columns, 2.8 * rows),
            squeeze=False,
            constrained_layout=True,
        )
        extent = (
            self.grid.lower[0],
            self.grid.upper[0],
            self.grid.lower[1],
            self.grid.upper[1],
        )
        for case, axis in enumerate(axes.flat):
            if case >= shown_cases:
                axis.set_visible(False)
                continue
            image = axis.imshow(
                final_flux[case].T,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="viridis",
            )
            axis.set_title(f"Case {case}")
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            figure.colorbar(image, ax=axis, shrink=0.75)
        figure.savefig(output, dpi=180)
        plt.close(figure)
        return output


def run_ensemble(
    simulation: Simulation,
    equilibria: Sequence[Equilibrium],
) -> EnsembleResult:
    """Run independent initial conditions over a JAX device mesh."""
    if simulation.integrator != "rk4":
        raise ValueError("run_ensemble currently supports the RK4 integrator")
    cases = tuple(equilibria)
    if not cases:
        raise ValueError("equilibria must contain at least one case")

    device_count = 1 if simulation.device_count is None else simulation.device_count
    if device_count < 1:
        raise ValueError("device_count must be at least 1")
    if len(cases) % device_count:
        raise ValueError("ensemble size must be divisible by device_count")
    if jax.process_count() > 1 and device_count != jax.device_count():
        raise ValueError("a distributed ensemble must use every global JAX device")
    if len(cases) % jax.process_count():
        raise ValueError("ensemble size must divide evenly over JAX processes")

    grid = CartesianGrid(
        shape=simulation.shape,
        lower=simulation.lower,
        upper=simulation.upper,
    )
    parameters = ReducedMHDParams(
        resistivity=simulation.resistivity,
        viscosity=simulation.viscosity,
    )
    mesh = make_device_mesh(device_count)
    local_count = len(cases) // jax.process_count()
    start = jax.process_index() * local_count
    local_cases = cases[start : start + local_count]
    local_fields = []
    for case in local_cases:
        state = case.initial_state(grid)
        local_fields.append(
            np.stack((np.asarray(state.psi), np.asarray(state.omega)))
        )
    host_fields = np.stack(local_fields)
    sharding = NamedSharding(
        mesh,
        PartitionSpec("device", None, None, None),
    )
    if jax.process_count() == 1:
        initial_fields = jax.device_put(host_fields, sharding)
    else:
        initial_fields = jax.make_array_from_process_local_data(
            sharding,
            host_fields,
            global_shape=(len(cases), 2, *simulation.shape),
        )

    def single_rhs(field_pair: jax.Array) -> jax.Array:
        rhs = reduced_mhd_rhs_spectral(
            ReducedMHDState(psi=field_pair[0], omega=field_pair[1]),
            parameters,
            lengths=grid.lengths,
            terms=simulation.terms,
            dealiasing=simulation.dealiasing,
            ny=simulation.shape[1],
        )
        return jnp.stack((rhs.psi, rhs.omega))

    batched_rhs = jax.vmap(single_rhs)

    def advance(fields_hat: jax.Array, steps: int):
        def advance_local(local_hat: jax.Array):
            local_hat = advance_rk4(local_hat, batched_rhs, dt=simulation.dt, steps=steps)
            return local_hat, jnp.fft.irfft2(local_hat, s=simulation.shape)

        sharded = shard_batch(advance_local, mesh=mesh, input_rank=4, output_rank=4)
        return *sharded(fields_hat), None

    def stable_dt(fields: jax.Array) -> jax.Array:
        states = ReducedMHDState(psi=fields[:, 0], omega=fields[:, 1])
        return jnp.nanmin(jax.vmap(simulation._stable_dt)(states))

    chunks = run_chunks(
        advance,
        jax.jit(jnp.fft.rfft2)(initial_fields),
        initial_fields,
        dt=simulation.dt,
        steps=simulation.steps,
        save_every=simulation.save_every,
        stable_dt=stable_dt,
        stop=False,
        verbose=simulation.verbose,
    )
    fields = stack_states(chunks.states, axis=1)

    def case_is_finite(case: jax.Array) -> jax.Array:
        final = ReducedMHDState(psi=case[-1, 0], omega=case[-1, 1])
        energy = total_energy(final, lengths=grid.lengths)
        return jnp.isfinite(case).all() & jnp.isfinite(energy)

    replicated = NamedSharding(mesh, PartitionSpec())
    finite = np.asarray(jax.jit(jax.vmap(case_is_finite), out_shardings=replicated)(fields))
    if not finite.all():
        warnings.warn(
            f"non-finite fields or energy in cases {np.flatnonzero(~finite).tolist()}; reduce dt.",
            RuntimeWarning,
            stacklevel=3,
        )
    trajectory = ReducedMHDTrajectory(
        times=chunks.times,
        states=ReducedMHDState(psi=fields[:, :, 0], omega=fields[:, :, 1]),
    )
    config = simulation._config(device_count)
    del config["equilibrium"]
    result = EnsembleResult(
        trajectory=trajectory,
        finite=finite,
        grid=grid,
        config={
            **config,
            "equilibria": [component_record(case) for case in cases],
            "ensemble_size": len(cases),
            "parallel_axis": "case",
            **({"time_step_warning": chunks.dt_warning} if chunks.dt_warning else {}),
        },
        compile_seconds=chunks.compile_seconds,
        run_seconds=chunks.run_seconds,
        device_count=device_count,
    )
    if simulation.verbose and jax.process_index() == 0:
        result.print_summary()
    return result

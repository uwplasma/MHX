"""The 3D run path behind ``mhx.Simulation(equations="mhd3d")``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jaxtyping import Array
from rich.console import Console
from rich.table import Table

from mhx._checks import is_traced, nan_unless, to_host
from mhx.ensemble import component_record
from mhx.equations import mhd3d
from mhx.numerics.spectral.pfft import shard_spectral
from mhx.run_loop import require_finite_energy, run_chunks
from mhx.state.mhd3d import MHD3DParams, MHD3DState, MHD3DTrajectory
from mhx.time_integrators.exponential import evolve_etdrk4
from mhx.time_integrators.low_storage import evolve_if_rk3


class Equilibrium3D(Protocol):
    """Objects that build component-first real ``(v, b)`` fields."""

    def initial_fields(
        self, shape: tuple[int, int, int]
    ) -> tuple[Array, Array]: ...


@dataclass(frozen=True)
class MHD3DResult:
    """Trajectory, diagnostics, and timings from one 3D simulation.

    ``valid`` and ``unstable_dt`` are as in :class:`mhx.simulation.SimulationResult`.
    """

    trajectory: MHD3DTrajectory
    shape: tuple[int, int, int]
    parameters: MHD3DParams
    config: dict[str, object]
    diagnostics: dict[str, object]
    compile_seconds: float
    run_seconds: float
    device_count: int
    lengths: tuple[float, float, float] = (2.0 * np.pi,) * 3
    valid: bool | Array = True
    unstable_dt: bool | Array = False

    @property
    def final_state(self) -> MHD3DState:
        """Return the last saved spectral state."""
        return jax.tree.map(lambda leaf: leaf[-1], self.trajectory.states)

    @property
    def final_time(self) -> float:
        """Return the time of the last saved state."""
        return float(self.trajectory.times[-1])

    def print_summary(self, *, console: Console | None = None) -> None:
        """Print the main run results as a compact table."""
        output = console or Console()
        table = Table(title="MHX 3D result", show_header=False)
        table.add_column("Quantity", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Final time", f"{self.final_time:.6g}")
        table.add_row("Saved states", str(self.trajectory.times.shape[0]))
        table.add_row("Devices", str(self.device_count))
        table.add_row("Compile time", f"{self.compile_seconds:.3f} s")
        table.add_row("Run time", f"{self.run_seconds:.3f} s")
        table.add_row(
            "Initial energy", f"{float(self.diagnostics['initial_total_energy']):.6e}"
        )
        table.add_row(
            "Final energy", f"{float(self.diagnostics['final_total_energy']):.6e}"
        )
        table.add_row(
            "Max |div B|",
            f"{float(self.diagnostics['final_magnetic_divergence_linf']):.3e}",
        )
        output.print(table)

    def save(self, path: str | Path) -> Path:
        """Save the real-space field history and metadata to one NPZ file."""
        output = Path(path)
        if output.suffix != ".npz":
            output = output / "trajectory.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        # Transform one saved frame at a time: transforming the whole
        # trajectory at once exhausts device memory after large runs.
        frames = int(self.trajectory.times.shape[0])
        velocity = np.stack(
            [
                np.asarray(
                    mhd3d.to_physical(
                        self.trajectory.states.v_hat[i], shape=self.shape
                    )
                )
                for i in range(frames)
            ]
        )
        magnetic = np.stack(
            [
                np.asarray(
                    mhd3d.to_physical(
                        self.trajectory.states.b_hat[i], shape=self.shape
                    )
                )
                for i in range(frames)
            ]
        )
        np.savez_compressed(
            output,
            schema="mhx.mhd3d_trajectory.v1",
            dimension=3,
            times=np.asarray(self.trajectory.times),
            velocity=velocity,
            magnetic=magnetic,
            config=np.asarray(str(self.config)),
            diagnostics=np.asarray(str(self.diagnostics)),
        )
        return output

    def plot(self, path: str | Path) -> Path:
        """Write a four-panel summary: |j| midplane, |v| midplane, energies."""
        import matplotlib.pyplot as plt

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "font.size": 10,
            }
        )

        k = mhd3d.wavevectors(self.shape, self.lengths)
        final = self.final_state
        current = mhd3d.to_physical(
            mhd3d.curl_hat(final.b_hat, k), shape=self.shape
        )
        velocity = mhd3d.to_physical(final.v_hat, shape=self.shape)
        mid = self.shape[2] // 2
        current_slice = np.asarray(
            jnp.sqrt(jnp.sum(current * current, axis=0))[:, :, mid]
        )
        speed_slice = np.asarray(
            jnp.sqrt(jnp.sum(velocity * velocity, axis=0))[:, :, mid]
        )

        history = [
            mhd3d.energies(
                jax.tree.map(lambda leaf, i=i: leaf[i], self.trajectory.states),
                shape=self.shape,
            )
            for i in range(len(self.trajectory.times))
        ]
        times = np.asarray(self.trajectory.times)

        figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), constrained_layout=True)
        for axis, field, title, clabel in (
            (axes[0, 0], current_slice, r"$|\mathbf{j}|$, midplane", r"$|\mathbf{j}|$"),
            (axes[0, 1], speed_slice, r"$|\mathbf{v}|$, midplane", r"$|\mathbf{v}|$"),
        ):
            image = axis.imshow(field.T, origin="lower", cmap="jet")
            axis.set_title(title)
            axis.set_xlabel("grid x")
            axis.set_ylabel("grid y")
            cbar = figure.colorbar(image, ax=axis, shrink=0.82)
            cbar.set_label(clabel)

        axes[1, 0].plot(times, [float(h["kinetic"]) for h in history], label="kinetic")
        axes[1, 0].plot(times, [float(h["magnetic"]) for h in history], label="magnetic")
        axes[1, 0].plot(times, [float(h["total"]) for h in history], label="total")
        axes[1, 0].set_xlabel("time")
        axes[1, 0].set_title("Mean energy")
        axes[1, 0].grid(True, alpha=0.25)
        axes[1, 0].legend(frameon=False)

        axes[1, 1].plot(times, [float(h["cross_helicity"]) for h in history])
        axes[1, 1].set_xlabel("time")
        axes[1, 1].set_title("Cross helicity")
        axes[1, 1].grid(True, alpha=0.25)

        figure.suptitle(
            f"MHX 3D incompressible MHD  —  "
            f"{getattr(type(self), '__name__', 'run')}",
            fontsize=13,
        )
        figure.savefig(output, dpi=200)
        plt.close(figure)
        return output


def resolved_initial_fields(
    simulation, k: Array, mask: Array, mesh: Mesh | None = None
) -> tuple[Array, Array]:
    """Return the spectral ``(v, b)``, solenoidal and cut at the dealiasing mask.

    Modes above the mask would enter the products and return as aliasing
    errors. The products are cut there, so no such mode grows back.
    """
    equilibrium, equations = simulation.equilibrium, simulation.equations
    if not hasattr(equilibrium, "initial_fields"):
        raise TypeError(
            f"equations={equations!r} needs a 3D equilibrium with initial_fields, "
            "for example mhx.OrszagTang3DEquilibrium()"
        )
    sides = getattr(equilibrium, "equal_box_sides", 1)
    lengths = [b - a for a, b in zip(simulation.lower, simulation.upper, strict=True)][:sides]
    traced = any(isinstance(length, jax.core.Tracer) for length in lengths)
    if sides > 1 and not traced and not np.allclose(lengths, lengths[0], rtol=1.0e-5, atol=0.0):
        raise ValueError(
            f"{type(equilibrium).__name__} needs a box with equal {'xyz'[:sides]} sides; "
            "its fields are not divergence-free otherwise"
        )
    velocity, magnetic = equilibrium.initial_fields(simulation.shape)
    fields = tuple(
        mhd3d.project(mhd3d.to_spectral(field, mesh=mesh), k) * mask
        for field in (velocity, magnetic)
    )
    if sides > 1 and traced:
        length_array = jnp.asarray(lengths)
        equal = jnp.allclose(length_array, length_array[0], rtol=1.0e-5, atol=0.0)
        fields = tuple(jnp.where(equal, field, jnp.nan) for field in fields)
    return fields


def slab_mesh(shape: tuple[int, int, int], device_count: int | None) -> tuple[Mesh | None, int]:
    """Return the device mesh (``None`` on one device) and the device count of a 3D run."""
    device_count = 1 if device_count is None else device_count
    if device_count < 1:
        raise ValueError(f"device_count must be at least 1, got {device_count}")
    if device_count == 1:
        return None, 1
    devices = jax.devices()[:device_count]
    if len(devices) < device_count:
        raise ValueError(
            f"requested device_count={device_count}, "
            f"only {len(devices)} JAX device(s) available"
        )
    # The transforms split the first axis in real space and the second in spectral space.
    if shape[0] % device_count or shape[1] % device_count:
        raise ValueError("shape[0] and shape[1] must divide evenly by device_count")
    return Mesh(np.asarray(devices), axis_names=("x",)), device_count


def run_mhd3d(simulation) -> MHD3DResult:
    """Execute the 3D path for a configured :class:`mhx.Simulation`."""
    shape = simulation.shape
    lengths = tuple(
        upper - lower
        for lower, upper in zip(simulation.lower, simulation.upper, strict=True)
    )
    equilibrium = simulation.equilibrium
    mesh, device_count = slab_mesh(shape, simulation.device_count)

    params = MHD3DParams(
        viscosity=simulation.viscosity,
        resistivity=simulation.resistivity,
        guide_field=getattr(simulation, "guide_field", (0.0, 0.0, 0.0)),
        dissipation_order=getattr(simulation, "dissipation_order", 1),
    )
    k = mhd3d.wavevectors(shape, lengths)
    mask = mhd3d.two_thirds_mask_rfft(shape)

    state0 = MHD3DState(*resolved_initial_fields(simulation, k, mask, mesh))
    state0 = jax.tree.map(lambda leaf: shard_spectral(leaf, mesh), state0)
    decay = mhd3d.decay_rates(params, k)

    def resolved_force(field_hat: Array, force: Array | float) -> Array:
        # As for the initial fields: pressure cancels the gradient part of a force, and
        # B stays divergence-free. ``mhd3d_nonlinear`` is only right for such fields.
        force = jnp.zeros(field_hat.shape, field_hat.dtype) + force
        return shard_spectral(mhd3d.project(force, k) * mask, mesh)

    forcing = simulation.forcing
    if forcing is not None:
        forcing = jax.tree.map(resolved_force, state0, forcing)

    def nonlinear(state: MHD3DState) -> MHD3DState:
        rhs = mhd3d.mhd3d_nonlinear(state, params, shape=shape, k=k, mask=mask, mesh=mesh)
        return rhs if forcing is None else jax.tree.map(jnp.add, rhs, forcing)

    # The integrating factor treats diffusion exactly, so only waves limit the
    # step. ``stability`` is the integrator's limit on the imaginary axis.
    evolve, stability = {
        "if_rk3": (evolve_if_rk3, math.sqrt(3.0)),
        "etdrk4": (evolve_etdrk4, 2.0 * math.sqrt(2.0)),
    }[simulation.integrator]

    def advance(state: MHD3DState, steps: int):
        saved = evolve(state, nonlinear, decay, dt=simulation.dt, steps=steps, save_every=steps)
        state = jax.tree.map(lambda leaf: leaf[-1], saved.states)
        return state, state, None

    k_max = jnp.asarray(
        [2.0 * math.pi * ((n - 1) // 3) / length for n, length in zip(shape, lengths, strict=True)]
    )

    def stable_dt(state: MHD3DState) -> Array:
        v = mhd3d.to_physical(state.v_hat, shape=shape, mesh=mesh)
        b = mhd3d.to_physical(state.b_hat, shape=shape, mesh=mesh)
        b = b + jnp.asarray(params.guide_field)[:, None, None, None]
        rate = jnp.maximum(
            jnp.tensordot(k_max, jnp.abs(v + b), 1), jnp.tensordot(k_max, jnp.abs(v - b), 1)
        ).max()
        return stability / rate

    traced = is_traced((simulation, state0))
    chunks = run_chunks(
        advance,
        state0,
        state0,
        dt=simulation.dt,
        steps=simulation.steps,
        save_every=simulation.save_every,
        stable_dt=stable_dt,
        verbose=simulation.verbose,
        traced=traced,
    )
    trajectory = MHD3DTrajectory(times=chunks.times, states=chunks.states)
    valid = chunks.finite & simulation._inputs_are_valid()
    if traced:
        final_state = jax.tree.map(lambda leaf: leaf[-1], trajectory.states)
        valid = valid & jnp.isfinite(mhd3d.energies(final_state, shape=shape)["total"])
        states, state0 = nan_unless(valid, (trajectory.states, state0))
        trajectory = trajectory._replace(states=states)

    initial_energy = mhd3d.energies(state0, shape=shape)
    final_state = jax.tree.map(lambda leaf: leaf[-1], trajectory.states)
    final_energy = mhd3d.energies(final_state, shape=shape)
    diagnostics: dict[str, object] = {
        "initial_total_energy": to_host(initial_energy["total"]),
        "final_total_energy": to_host(final_energy["total"]),
        "final_kinetic_energy": to_host(final_energy["kinetic"]),
        "final_magnetic_energy": to_host(final_energy["magnetic"]),
        "final_cross_helicity": to_host(final_energy["cross_helicity"]),
        "final_magnetic_divergence_linf": to_host(
            mhd3d.divergence_linf(final_state.b_hat, k, shape=shape)
        ),
        "final_velocity_divergence_linf": to_host(
            mhd3d.divergence_linf(final_state.v_hat, k, shape=shape)
        ),
    }
    require_finite_energy(diagnostics["final_total_energy"], chunks.dt_warning)
    if chunks.dt_warning:
        diagnostics["time_step_warning"] = chunks.dt_warning
    record = component_record(equilibrium)
    config = {
        "equations": "mhd3d",
        "shape": list(shape),
        "lower": [to_host(bound) for bound in simulation.lower],
        "upper": [to_host(bound) for bound in simulation.upper],
        "guide_field": [to_host(part) for part in simulation.guide_field],
        "dissipation_order": int(simulation.dissipation_order),
        "forced": simulation.forcing is not None,
        "viscosity": to_host(simulation.viscosity),
        "resistivity": to_host(simulation.resistivity),
        "dt": float(simulation.dt),
        "t_end": float(simulation.t_end),
        "save_every": int(simulation.save_every),
        "integrator": simulation.integrator,
        "equilibrium": record["name"],
        "equilibrium_parameters": record["parameters"],
    }
    return MHD3DResult(
        trajectory=trajectory,
        shape=shape,
        parameters=params,
        config=config,
        diagnostics=diagnostics,
        compile_seconds=chunks.compile_seconds,
        run_seconds=chunks.run_seconds,
        device_count=device_count,
        lengths=lengths,
        valid=valid,
        unstable_dt=chunks.unstable_dt,
    )

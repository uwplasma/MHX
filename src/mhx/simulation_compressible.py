"""The compressible run path behind ``mhx.Simulation(equations="compressible")``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from rich.console import Console
from rich.table import Table

from mhx._checks import is_traced, nan_unless, to_host
from mhx.ensemble import component_record
from mhx.equations import mhd3d
from mhx.equations.compressible import (
    CompressibleParams,
    CompressibleState,
    compressible_nonlinear,
)
from mhx.numerics.spectral.pfft import shard_spectral
from mhx.run_loop import run_chunks
from mhx.simulation3d import resolved_initial_fields, slab_mesh
from mhx.state.mhd3d import MHD3DTrajectory
from mhx.time_integrators.low_storage import evolve_if_rk3


@dataclass(frozen=True)
class CompressibleResult:
    """Trajectory, diagnostics, and timings from a compressible run.

    ``valid`` is as in :class:`mhx.simulation.SimulationResult`. ``unstable_dt`` is
    always false, because this model has no stability estimate.
    """

    trajectory: MHD3DTrajectory
    shape: tuple[int, int, int]
    parameters: CompressibleParams
    config: dict[str, object]
    diagnostics: dict[str, object]
    compile_seconds: float
    run_seconds: float
    device_count: int
    lengths: tuple[float, float, float] = (2.0 * np.pi,) * 3
    valid: bool | jax.Array = True
    unstable_dt: bool | jax.Array = False

    @property
    def final_state(self) -> CompressibleState:
        """Return the last saved spectral state."""
        return jax.tree.map(lambda leaf: leaf[-1], self.trajectory.states)

    @property
    def final_time(self) -> float:
        """Return the time of the last saved state."""
        return float(self.trajectory.times[-1])

    def print_summary(self, *, console: Console | None = None) -> None:
        """Print the main run results as a compact table."""
        output = console or Console()
        table = Table(title="MHX compressible result", show_header=False)
        table.add_column("Quantity", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Final time", f"{self.final_time:.6g}")
        table.add_row("Saved states", str(self.trajectory.times.shape[0]))
        table.add_row("Devices", str(self.device_count))
        table.add_row("Compile time", f"{self.compile_seconds:.3f} s")
        table.add_row("Run time", f"{self.run_seconds:.3f} s")
        table.add_row(
            "Density spread",
            f"{float(self.diagnostics['final_density_relative_spread']):.3e}",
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
        frames = int(self.trajectory.times.shape[0])

        def frame(transformer, index):
            return np.asarray(transformer(index))

        density = np.stack(
            [
                np.exp(
                    np.asarray(
                        mhd3d.to_physical(
                            self.trajectory.states.lnrho_hat[i][None],
                            shape=self.shape,
                        )[0]
                    )
                )
                for i in range(frames)
            ]
        )
        velocity = np.stack(
            [
                np.asarray(
                    mhd3d.to_physical(
                        self.trajectory.states.u_hat[i], shape=self.shape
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
            schema="mhx.compressible_trajectory.v1",
            dimension=3,
            times=np.asarray(self.trajectory.times),
            density=density,
            velocity=velocity,
            magnetic=magnetic,
            config=np.asarray(str(self.config)),
            diagnostics=np.asarray(str(self.diagnostics)),
        )
        return output

    def plot(self, path: str | Path) -> Path:
        """Write a four-panel summary: density, |j|, log-density spread, energies."""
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
        density = np.exp(
            np.asarray(
                mhd3d.to_physical(final.lnrho_hat[None], shape=self.shape)[0]
            )
        )
        current = np.asarray(
            mhd3d.to_physical(mhd3d.curl_hat(final.b_hat, k), shape=self.shape)
        )
        mid = self.shape[2] // 2
        current_slice = np.sqrt(np.sum(current * current, axis=0))[:, :, mid]

        times = np.asarray(self.trajectory.times)
        spreads = [
            float(
                np.std(
                    np.asarray(
                        mhd3d.to_physical(
                            self.trajectory.states.lnrho_hat[i][None],
                            shape=self.shape,
                        )[0]
                    )
                )
            )
            for i in range(len(times))
        ]

        figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), constrained_layout=True)
        image = axes[0, 0].imshow(density[:, :, mid].T, origin="lower", cmap="jet")
        axes[0, 0].set_title(r"density $\rho$, midplane")
        axes[0, 0].set_xlabel("grid x")
        axes[0, 0].set_ylabel("grid y")
        cbar = figure.colorbar(image, ax=axes[0, 0], shrink=0.82)
        cbar.set_label(r"$\rho$")

        image = axes[0, 1].imshow(current_slice.T, origin="lower", cmap="jet")
        axes[0, 1].set_title(r"$|\mathbf{j}|$, midplane")
        axes[0, 1].set_xlabel("grid x")
        axes[0, 1].set_ylabel("grid y")
        cbar = figure.colorbar(image, ax=axes[0, 1], shrink=0.82)
        cbar.set_label(r"$|\mathbf{j}|$")

        axes[1, 0].plot(times, spreads)
        axes[1, 0].set_xlabel("time")
        axes[1, 0].set_title(r"$\sigma(\ln\rho)$")
        axes[1, 0].grid(True, alpha=0.25)

        axes[1, 1].axis("off")

        figure.suptitle(
            f"MHX compressible MHD  —  "
            f"{getattr(type(self), '__name__', 'run')}",
            fontsize=13,
        )
        figure.savefig(output, dpi=200)
        plt.close(figure)
        return output


def run_compressible(simulation) -> CompressibleResult:
    """Execute the compressible path for a configured :class:`mhx.Simulation`."""
    shape = simulation.shape
    lengths = tuple(
        upper - lower
        for lower, upper in zip(simulation.lower, simulation.upper, strict=True)
    )
    equilibrium = simulation.equilibrium

    mesh, device_count = slab_mesh(shape, simulation.device_count)

    params = CompressibleParams(
        sound_speed=simulation.sound_speed,
        viscosity=simulation.viscosity,
        bulk_viscosity=simulation.bulk_viscosity,
        resistivity=simulation.resistivity,
        guide_field=simulation.guide_field,
    )
    k = mhd3d.wavevectors(shape, lengths)
    mask = mhd3d.two_thirds_mask_rfft(shape)

    u_hat, b_hat = resolved_initial_fields(simulation, k, mask, mesh)
    spectral = mhd3d.spectral_shape(shape)
    state0 = CompressibleState(
        lnrho_hat=jnp.zeros(spectral, dtype=complex),
        u_hat=u_hat,
        b_hat=b_hat,
    )
    state0 = jax.tree.map(lambda leaf: shard_spectral(leaf, mesh), state0)
    zero_decay = CompressibleState(
        lnrho_hat=jnp.zeros(spectral),
        u_hat=jnp.zeros((3, *spectral)),
        b_hat=jnp.zeros((3, *spectral)),
    )

    def nonlinear(state: CompressibleState) -> CompressibleState:
        return compressible_nonlinear(
            state, params, shape=shape, k=k, mask=mask, mesh=mesh
        )

    def advance(state: CompressibleState, steps: int):
        saved = evolve_if_rk3(
            state, nonlinear, zero_decay, dt=simulation.dt, steps=steps, save_every=steps
        )
        state = jax.tree.map(lambda leaf: leaf[-1], saved.states)
        return state, state, None

    traced = is_traced((simulation, state0))
    chunks = run_chunks(
        advance,
        state0,
        state0,
        dt=simulation.dt,
        steps=simulation.steps,
        save_every=simulation.save_every,
        verbose=simulation.verbose,
        traced=traced,
    )
    trajectory = MHD3DTrajectory(times=chunks.times, states=chunks.states)
    valid = chunks.finite & simulation._inputs_are_valid()
    if traced:
        trajectory = trajectory._replace(states=nan_unless(valid, trajectory.states))

    final = jax.tree.map(lambda leaf: leaf[-1], trajectory.states)
    lnrho = mhd3d.to_physical(final.lnrho_hat[None], shape=shape, mesh=mesh)[0]
    diagnostics: dict[str, object] = {
        "final_density_relative_spread": to_host(jnp.std(jnp.exp(lnrho))),
        "final_magnetic_divergence_linf": to_host(
            mhd3d.divergence_linf(final.b_hat, k, shape=shape)
        ),
        "final_velocity_max": to_host(
            jnp.max(
                jnp.abs(mhd3d.to_physical(final.u_hat, shape=shape, mesh=mesh))
            )
        ),
    }
    record = component_record(equilibrium)
    config = {
        "equations": "compressible",
        "shape": list(shape),
        "lower": [to_host(bound) for bound in simulation.lower],
        "upper": [to_host(bound) for bound in simulation.upper],
        "guide_field": [to_host(part) for part in simulation.guide_field],
        "sound_speed": to_host(simulation.sound_speed),
        "viscosity": to_host(simulation.viscosity),
        "bulk_viscosity": to_host(simulation.bulk_viscosity),
        "resistivity": to_host(simulation.resistivity),
        "dt": float(simulation.dt),
        "t_end": float(simulation.t_end),
        "save_every": int(simulation.save_every),
        "integrator": "if_rk3",
        "equilibrium": record["name"],
        "equilibrium_parameters": record["parameters"],
    }
    return CompressibleResult(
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

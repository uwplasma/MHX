"""A small public API for running reduced-MHD simulations."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from rich.console import Console
from rich.table import Table

from mhx._checks import is_known, is_traced, nan_unless, require_nonnegative, to_host
from mhx.config import DiagnosticsConfig, NumericsConfig, RunConfig
from mhx.diagnostics import compute_reduced_mhd_diagnostics, total_energy, trajectory_energies
from mhx.diagnostics.reduced_mhd import check_resolved_mode
from mhx.ensemble import EnsembleResult, component_record, run_ensemble
from mhx.equations.reduced_mhd import (
    current_density,
    reduced_mhd_rhs,
    reduced_mhd_rhs_spectral,
    stream_function,
    to_physical_state,
    to_spectral_state,
)
from mhx.grids import CartesianGrid
from mhx.io import write_reduced_mhd_trajectory_npz
from mhx.numerics import spectral_diffusion_preconditioner
from mhx.numerics.spectral import gradient
from mhx.parallel import make_spatial_sharding, shard_state
from mhx.physics import (
    Equilibrium,
    PeriodicDoubleHarrisEquilibrium,
    PhysicsTerm,
    build_equilibrium,
    build_physics_terms,
)
from mhx.run_loop import require_finite_energy, run_chunks
from mhx.state import ReducedMHDParams, ReducedMHDState, ReducedMHDTrajectory
from mhx.time_integrators import advance_rk4, evolve_backward_euler

Integrator = Literal["rk4", "backward_euler"]

# RK4 is stable for dt * rate up to these values on the two axes.
RK4_REAL_LIMIT = 2.785
RK4_IMAGINARY_LIMIT = 2.0 * math.sqrt(2.0)


@dataclass(frozen=True)
class SimulationResult:
    """Fields, diagnostics, and timing data from one simulation.

    Use :meth:`print_summary`, :meth:`plot`, and :meth:`save` after a run.
    The full saved field history is available through :attr:`trajectory`.

    ``valid`` is false when backward Euler did not converge. Inside ``jax.grad`` or
    ``jax.jit`` a traced input cannot raise, so it is also false there where a normal
    run raises, for example for a negative, NaN or infinite dissipation coefficient; the
    fields and energies are then NaN. ``unstable_dt`` is true when the time step was
    above the stability estimate. It does not make a run invalid, but finite results can
    then be wrong. False means only that no warning was triggered: backward Euler and
    the compressible model have no estimate, and the 2D estimate leaves out physics
    terms.
    """

    trajectory: ReducedMHDTrajectory
    initial_state: ReducedMHDState
    grid: CartesianGrid
    parameters: ReducedMHDParams
    config: dict[str, object]
    diagnostics: dict[str, object]
    compile_seconds: float
    run_seconds: float
    device_count: int
    valid: bool | jax.Array = True
    unstable_dt: bool | jax.Array = False

    @property
    def final_state(self) -> ReducedMHDState:
        """Return the last saved magnetic-flux and vorticity fields."""
        return ReducedMHDState(
            psi=self.trajectory.states.psi[-1],
            omega=self.trajectory.states.omega[-1],
        )

    @property
    def final_time(self) -> float:
        """Return the time of the last saved state."""
        return float(self.trajectory.times[-1])

    def print_summary(self, *, console: Console | None = None) -> None:
        """Print the main run results as a compact Rich table."""
        output = console or Console()
        table = Table(title="MHX result", show_header=False)
        table.add_column("Quantity", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Final time", f"{self.final_time:.6g}")
        table.add_row("Saved states", str(self.trajectory.times.shape[0]))
        table.add_row("Devices", str(self.device_count))
        table.add_row("Compile time", f"{self.compile_seconds:.3f} s")
        table.add_row("Run time", f"{self.run_seconds:.3f} s")
        table.add_row(
            "Initial energy",
            f"{float(self.diagnostics['initial_total_energy']):.6e}",
        )
        table.add_row(
            "Final energy",
            f"{float(self.diagnostics['final_total_energy']):.6e}",
        )
        output.print(table)

    def save(self, path: str | Path) -> Path:
        """Save all retained fields and metadata to one compressed NPZ file.

        If ``path`` has no ``.npz`` suffix, MHX writes ``path/trajectory.npz``.
        """
        output = Path(path)
        if output.suffix != ".npz":
            output = output / "trajectory.npz"
        return write_reduced_mhd_trajectory_npz(
            output,
            trajectory=self.trajectory,
            config=self.config,
            diagnostics=self.diagnostics,
        )

    def plot(self, path: str | Path) -> Path:
        """Write a four-panel summary of the fields and energy history.

        The second panel shows the island flux, the deviation of the final
        flux from its y average. The total flux is visually dominated by the
        equilibrium, so the island view is the one that shows reconnection.
        """
        import matplotlib.pyplot as plt

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        initial_flux = np.asarray(self.initial_state.psi)
        final_flux = np.asarray(self.final_state.psi)
        island_flux = final_flux - final_flux.mean(axis=1, keepdims=True)
        final_current = np.asarray(current_density(self.final_state.psi, lengths=self.grid.lengths))
        energies = trajectory_energies(self.trajectory, lengths=self.grid.lengths)
        extent = (
            self.grid.lower[0],
            self.grid.upper[0],
            self.grid.lower[1],
            self.grid.upper[1],
        )

        figure, axes = plt.subplots(2, 2, figsize=(9.0, 7.0), constrained_layout=True)
        initial_image = axes[0, 0].imshow(
            initial_flux.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="viridis",
        )
        axes[0, 0].set_title("Initial magnetic flux")
        figure.colorbar(initial_image, ax=axes[0, 0], shrink=0.8)

        island_limit = max(float(np.max(np.abs(island_flux))), np.finfo(float).eps)
        island_image = axes[0, 1].imshow(
            island_flux.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-island_limit,
            vmax=island_limit,
        )
        axes[0, 1].contour(
            *self.grid.axes(),
            final_flux.T,
            colors="black",
            linewidths=0.4,
            levels=12,
        )
        axes[0, 1].set_title(f"Island flux at t = {self.final_time:.3g}")
        figure.colorbar(island_image, ax=axes[0, 1], shrink=0.8)

        current_limit = max(float(np.max(np.abs(final_current))), np.finfo(float).eps)
        current_image = axes[1, 0].imshow(
            final_current.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-current_limit,
            vmax=current_limit,
        )
        axes[1, 0].set_title("Final current density")
        figure.colorbar(current_image, ax=axes[1, 0], shrink=0.8)

        axes[1, 1].plot(energies["time"], energies["magnetic"], label="magnetic")
        axes[1, 1].plot(energies["time"], energies["kinetic"], label="kinetic")
        axes[1, 1].plot(energies["time"], energies["total"], label="total")
        axes[1, 1].set_title("Mean energy")
        axes[1, 1].set_xlabel("time")
        axes[1, 1].legend(frameon=False)

        for axis in axes.flat[:3]:
            axis.set_xlabel("x")
            axis.set_ylabel("y")
        figure.savefig(output, dpi=180)
        plt.close(figure)
        return output


@dataclass(frozen=True)
class Simulation:
    """Configure and run a periodic two-dimensional reduced-MHD model.

    The default initial condition is a seeded double-Harris current sheet.
    MHX builds the physics operators. SOLVAX supplies the nonlinear and Krylov
    solvers used by the backward-Euler option.

    Args:
        shape: Global grid points in the two periodic directions.
        lower: Lower coordinate bound in each direction.
        upper: Upper coordinate bound in each direction.
        equilibrium: Object that builds the initial state.
        resistivity: Magnetic diffusivity.
        viscosity: Viscous diffusivity.
        dt: Fixed time step.
        t_end: Final simulation time.
        save_every: Save one state after this many steps.
        integrator: ``"rk4"`` or ``"backward_euler"``.
        dealiasing: Spectral product filter. Use ``"two_thirds"`` for runs.
        device_count: Number of JAX devices. Leave unset for one device.
        verbose: Print configuration and timing information.
        terms: Extra MHX physics terms applied to the right-hand side.
        forcing: Constant force of an ``"mhd3d"`` run, an ``MHD3DState`` of half-spectrum
            fields that is added to the right-hand sides of ``v`` and ``B``. Its gradient
            part and the modes above the two-thirds filter are removed first.
        solver: Tolerances, iteration limits and preconditioner of the
            ``"backward_euler"`` integrator. Its other entries are not read.
        diagnostics: Diagnostics of a 2D run, besides energy and divergence.
    """

    shape: tuple[int, int] = (64, 64)
    lower: tuple[float, float] = (0.0, 0.0)
    upper: tuple[float, float] = (2.0 * math.pi, 2.0 * math.pi)
    equilibrium: Equilibrium = field(
        default_factory=lambda: PeriodicDoubleHarrisEquilibrium(
            width=0.4,
            perturbation_amplitude=1.0e-3,
            perturbation_mode=(2, 1),
        )
    )
    resistivity: float = 5.0e-3
    viscosity: float = 5.0e-3
    dt: float = 2.0e-2
    t_end: float = 2.0
    save_every: int = 10
    integrator: str = "rk4"
    dealiasing: str = "two_thirds"
    device_count: int | None = None
    verbose: bool = True
    terms: tuple[PhysicsTerm, ...] = ()
    equations: str = "reduced_mhd"
    guide_field: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dissipation_order: int = 1
    forcing: object | None = None
    sound_speed: float = 1.0
    bulk_viscosity: float = 0.0
    solver: NumericsConfig = NumericsConfig()
    diagnostics: DiagnosticsConfig = DiagnosticsConfig(quantities=("energy", "divergence_error"))

    def __post_init__(self) -> None:
        """Reject invalid settings before JAX starts a compilation."""
        if self.equations not in ("reduced_mhd", "mhd3d", "compressible"):
            raise ValueError(
                "equations must be 'reduced_mhd', 'mhd3d', or 'compressible'"
            )
        if self.equations in ("mhd3d", "compressible"):
            if len(self.shape) != 3 or any(points < 4 for points in self.shape):
                raise ValueError(
                    f"equations={self.equations!r} needs three grid sizes of "
                    "at least 4"
                )
            if self.integrator == "rk4":
                # The 3D production stepper; keeps the 2D default untouched.
                object.__setattr__(self, "integrator", "if_rk3")
            if self.integrator not in ("if_rk3", "etdrk4"):
                raise ValueError("3D integrator must be 'if_rk3' or 'etdrk4'")
            if len(self.lower) == len(self.upper) == 2:
                object.__setattr__(self, "lower", (*self.lower, 0.0))
                object.__setattr__(self, "upper", (*self.upper, 2.0 * math.pi))
            self._validate_time_settings()
            return
        if len(self.shape) != 2 or any(points < 4 for points in self.shape):
            raise ValueError("shape must contain two grid sizes of at least 4")
        if self.integrator not in ("rk4", "backward_euler"):
            raise ValueError("integrator must be 'rk4' or 'backward_euler'")
        check_resolved_mode(self.diagnostics.mode, self.shape)
        self._validate_time_settings()

    @classmethod
    def from_config(cls, config: RunConfig, *, verbose: bool = True) -> Simulation:
        """Build a simulation from a :class:`mhx.config.RunConfig`.

        This is the bridge between a TOML file and the Python API:
        ``Simulation.from_config(load_config("run.toml")).run()`` does what
        ``mhx run run.toml`` does. The ``reduced_mhd``, ``mhd3d`` and
        ``compressible`` models are supported. The lightweight
        ``reduced_mhd_linear_tearing`` smoke model has its own runner.

        Args:
            config: A configuration whose ``time.t0`` is zero.
            verbose: Print the setup, timings and progress while running.
        """
        config = config.validated()
        physics = config.physics
        if physics.model == "reduced_mhd_linear_tearing":
            raise ValueError(
                "physics.model 'reduced_mhd_linear_tearing' is the smoke workflow; "
                "use 'reduced_mhd', 'mhd3d' or 'compressible' with Simulation.from_config"
            )
        if config.time.t0 != 0.0:
            raise ValueError("time.t0 must be 0 for Simulation runs")
        if not all(config.mesh.periodic):
            raise ValueError("Simulation runs need a periodic mesh")
        equilibrium = build_equilibrium(physics.equilibrium, physics.equilibrium_parameters)
        builder = "initial_state" if physics.model == "reduced_mhd" else "initial_fields"
        if not hasattr(equilibrium, builder):
            raise ValueError(
                f"equilibrium {physics.equilibrium!r} does not provide {builder}() "
                f"required by physics.model {physics.model!r}"
            )
        if physics.model != "reduced_mhd" and config.diagnostics != DiagnosticsConfig():
            raise ValueError(f"physics.model {physics.model!r} does not use [diagnostics]")
        terms = build_physics_terms(
            physics.rhs_terms,
            physics.term_parameters,
            plugin_modules=physics.plugin_modules,
            plugin_entry_point_groups=physics.plugin_entry_point_groups,
        )
        return cls(
            shape=config.mesh.shape,
            lower=config.mesh.lower,
            upper=config.mesh.upper,
            equilibrium=equilibrium,
            resistivity=physics.resistivity,
            viscosity=physics.viscosity,
            dt=config.time.dt,
            t_end=config.time.t1 - config.time.t0,
            save_every=config.time.save_every,
            integrator=config.numerics.time_integrator,
            dealiasing=config.numerics.dealiasing,
            device_count=config.numerics.device_count,
            verbose=verbose,
            terms=terms,
            equations=physics.model,
            guide_field=physics.guide_field,
            dissipation_order=physics.dissipation_order,
            sound_speed=physics.sound_speed,
            bulk_viscosity=physics.bulk_viscosity,
            solver=config.numerics,
            diagnostics=config.diagnostics,
        )

    def _validate_time_settings(self) -> None:
        """Checks shared by the 2D and 3D paths."""
        if is_traced((self.dt, self.t_end)):
            raise TypeError(
                "dt and t_end set the number of steps and cannot be traced; to "
                "differentiate in dt, use the functions of mhx.time_integrators"
            )
        if not len(self.lower) == len(self.upper) == len(self.shape):
            raise ValueError("lower, upper and shape must have the same length")
        for low, high in zip(self.lower, self.upper, strict=True):
            lo_val = np.asarray(low) if is_known(low) else None
            hi_val = np.asarray(high) if is_known(high) else None
            if (lo_val is not None and not np.all(np.isfinite(lo_val))) or (
                hi_val is not None and not np.all(np.isfinite(hi_val))
            ):
                raise ValueError("lower and upper must be finite")
            # Compare known bounds on the host before subtraction so closed-over
            # JAX arrays inside jax.jit stay concrete; traced bounds stay differentiable.
            if lo_val is not None and hi_val is not None:
                if np.any(hi_val <= lo_val):
                    raise ValueError("upper must exceed lower in every direction")
                # The solver's own subtraction, in its data type, where it can overflow or round.
                with jax.ensure_compile_time_eval(), np.errstate(over="ignore", invalid="ignore"):
                    length = np.asarray(high - low)
                if not np.all(np.isfinite(length)):
                    raise ValueError("upper - lower must be finite")
                if np.any(length <= 0.0):
                    raise ValueError("upper - lower is not positive in the data type of the bounds")
        require_nonnegative(self._dissipation_coefficients())
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.t_end <= 0.0:
            raise ValueError("t_end must be positive")
        if self.save_every < 1:
            raise ValueError("save_every must be at least 1")
        if self.dealiasing not in ("none", "two_thirds"):
            raise ValueError("dealiasing must be 'none' or 'two_thirds'")
        step_count = self.t_end / self.dt
        if not math.isclose(step_count, round(step_count), rel_tol=1.0e-10, abs_tol=1.0e-10):
            raise ValueError("t_end must be an integer multiple of dt")
        self._reject_unused_settings()

    def _reject_unused_settings(self) -> None:
        """Refuse settings that the chosen model would silently ignore."""
        requested = {
            "integrator='etdrk4'": self.integrator == "etdrk4",
            "dissipation_order": self.dissipation_order != 1,
            "forcing": self.forcing is not None,
            "terms": bool(self.terms),
            "dealiasing='none'": self.dealiasing == "none",
        }
        unused = {
            "reduced_mhd": ("dissipation_order", "forcing"),
            "mhd3d": ("terms", "dealiasing='none'"),
            "compressible": tuple(requested),
        }[self.equations]
        ignored = [name for name in unused if requested[name]]
        if ignored:
            raise ValueError(
                f"equations={self.equations!r} does not support {', '.join(ignored)}"
            )

    @property
    def steps(self) -> int:
        """Return the fixed number of time steps."""
        return int(round(self.t_end / self.dt))

    def run(self) -> SimulationResult:
        """Compile and run the configured simulation.

        Returns:
            A :class:`SimulationResult` with fields, diagnostics, and timings,
            or an :class:`mhx.simulation3d.MHD3DResult` for ``mhd3d`` runs.

        The run works inside ``jax.grad`` and ``jax.jit``, for example with a traced
        ``resistivity`` or ``upper``. It then prints nothing and the timings are NaN.
        Return arrays and flags from a jitted function, not the result object. A known
        bad input still raises. Where a traced one would raise in a normal run, or
        backward Euler does not converge, ``valid`` is false and the fields and energies
        are NaN. Their derivatives are NaN or zero: discard them whenever ``valid`` is
        false. Members of a batch are independent when each is differentiated by itself.
        For an input shared by the batch, take the gradient per member, drop the invalid
        ones, then sum. An unstable time step cannot warn there: check ``unstable_dt``,
        which is always false for backward Euler and the compressible model because they
        have no stability estimate.
        """
        if self.equations == "mhd3d":
            from mhx.simulation3d import run_mhd3d

            return run_mhd3d(self)
        if self.equations == "compressible":
            from mhx.simulation_compressible import run_compressible

            return run_compressible(self)
        if self.integrator == "backward_euler" and not jax.config.jax_enable_x64:
            warnings.warn(
                "backward_euler targets Newton tolerances near 1e-9, which "
                "float32 usually cannot reach, so the run may report "
                "implicit_converged=False. Set JAX_ENABLE_X64=1 for implicit "
                "runs.",
                UserWarning,
                stacklevel=2,
            )
        console = Console()
        grid = CartesianGrid(
            shape=self.shape,
            lower=self.lower,
            upper=self.upper,
        )
        parameters = ReducedMHDParams(
            resistivity=self.resistivity,
            viscosity=self.viscosity,
        )
        initial_state = self.equilibrium.initial_state(grid)
        traced = is_traced((self, initial_state))
        verbose = self.verbose and not traced
        effective_device_count = 1
        if self.device_count is not None:
            sharding_plan = make_spatial_sharding(self.shape, self.device_count)
            initial_state = shard_state(initial_state, sharding_plan)
            effective_device_count = sharding_plan.device_count

        if verbose:
            self._print_setup(console, effective_device_count)

        def rhs(state: ReducedMHDState) -> ReducedMHDState:
            return reduced_mhd_rhs(
                state,
                parameters,
                lengths=grid.lengths,
                terms=self.terms,
                dealiasing=self.dealiasing,
            )

        if self.integrator == "rk4":
            def spectral_rhs(state_hat: ReducedMHDState) -> ReducedMHDState:
                return reduced_mhd_rhs_spectral(
                    state_hat,
                    parameters,
                    lengths=grid.lengths,
                    terms=self.terms,
                    dealiasing=self.dealiasing,
                    ny=self.shape[1],
                )

            def advance(state_hat: ReducedMHDState, steps: int):
                state_hat = advance_rk4(state_hat, spectral_rhs, dt=self.dt, steps=steps)
                return state_hat, to_physical_state(state_hat, ny=self.shape[1]), None

            carry = to_spectral_state(initial_state)
        else:
            solver = self.solver
            preconditioner = None
            if solver.preconditioner != "none":
                preconditioner = spectral_diffusion_preconditioner(
                    parameters,
                    lengths=grid.lengths,
                    dt=self.dt,
                )

            def advance(state: ReducedMHDState, steps: int):
                solved = evolve_backward_euler(
                    state,
                    rhs,
                    dt=self.dt,
                    steps=steps,
                    save_every=steps,
                    preconditioner=preconditioner,
                    rtol=solver.rtol,
                    atol=solver.atol,
                    max_steps=solver.nonlinear_max_steps,
                    linear_restart=solver.linear_restart,
                    linear_max_restarts=solver.linear_max_restarts,
                )
                state = jax.tree.map(lambda leaf: leaf[-1], solved.trajectory.states)
                return state, state, solved._replace(trajectory=None)

            carry = initial_state

        if verbose:
            console.print("[cyan]Compile and run[/cyan] JAX program")
        chunks = run_chunks(
            advance,
            carry,
            initial_state,
            dt=self.dt,
            steps=self.steps,
            save_every=self.save_every,
            stable_dt=self._stable_dt if self.integrator == "rk4" else None,
            verbose=verbose,
            traced=traced,
        )
        compile_seconds, run_seconds = chunks.compile_seconds, chunks.run_seconds
        trajectory = ReducedMHDTrajectory(times=chunks.times, states=chunks.states)
        valid = chunks.finite & self._inputs_are_valid()
        stats = chunks.extras
        if self.integrator == "backward_euler":
            converged = jnp.all(stats.converged & stats.linear_converged)
            valid = valid & to_host(converged, bool)
        if traced:
            final_state = jax.tree.map(lambda leaf: leaf[-1], trajectory.states)
            valid = valid & jnp.isfinite(total_energy(final_state, lengths=grid.lengths))
            states, initial_state = nan_unless(valid, (trajectory.states, initial_state))
            trajectory = trajectory._replace(states=states)
        diagnostics = compute_reduced_mhd_diagnostics(
            trajectory,
            initial_state=initial_state,
            lengths=grid.lengths,
            quantities=tuple(
                dict.fromkeys(("energy", "divergence_error", *self.diagnostics.quantities))
            ),
            mode=self.diagnostics.mode,
            fit_time_window=self.diagnostics.fit_time_window,
            plugin_modules=self.diagnostics.plugin_modules,
            plugin_entry_point_groups=self.diagnostics.plugin_entry_point_groups,
        )
        require_finite_energy(diagnostics["final_total_energy"], chunks.dt_warning)
        if chunks.dt_warning:
            diagnostics["time_step_warning"] = chunks.dt_warning
        if self.integrator == "backward_euler":
            diagnostics.update(
                {
                    "implicit_converged": to_host(jnp.all(stats.converged), bool),
                    "implicit_linear_converged": to_host(
                        jnp.all(stats.linear_converged), bool
                    ),
                    "implicit_nonlinear_iterations": to_host(
                        jnp.sum(stats.nonlinear_iterations), int
                    ),
                    "implicit_linear_iterations": to_host(
                        jnp.sum(stats.linear_iterations), int
                    ),
                }
            )
            if not traced and not (
                diagnostics["implicit_converged"] and diagnostics["implicit_linear_converged"]
            ):
                warnings.warn(
                    "backward Euler did not converge on every step; reduce dt or change the "
                    "solver settings.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        diagnostics.update(
            final_time=float(trajectory.times[-1]),
            grid_shape=list(self.shape),
            mesh_lower=list(self.lower),
            mesh_upper=list(self.upper),
        )
        config = self._config(effective_device_count)
        result = SimulationResult(
            trajectory=trajectory,
            initial_state=initial_state,
            grid=grid,
            parameters=parameters,
            config=config,
            diagnostics=diagnostics,
            compile_seconds=compile_seconds,
            run_seconds=run_seconds,
            device_count=effective_device_count,
            valid=valid,
            unstable_dt=chunks.unstable_dt,
        )
        if verbose:
            console.print(
                f"[green]Done[/green] {self.steps} steps in {run_seconds:.3f} s "
                f"after {compile_seconds:.3f} s compilation"
            )
        return result

    def _dissipation_coefficients(self) -> list[tuple[str, Any]]:
        """Names and values of all coefficients that must be finite and not negative.

        These are the three of the simulation and those that a physics term lists in
        its ``dissipation_coefficients``.
        """
        names = ("resistivity", "viscosity", "bulk_viscosity")
        named = [(name, getattr(self, name)) for name in names]
        for term in self.terms:
            for name in getattr(term, "dissipation_coefficients", ()):
                named.append((f"{type(term).__name__}.{name}", getattr(term, name)))
        return named

    def _inputs_are_valid(self) -> bool | jax.Array:
        """Whether the box and every dissipation coefficient are finite and in range.

        Known values were checked before; this finds bad traced ones.
        """
        valid = True
        # Each axis by itself, with the length that the solver uses: an array of all bounds
        # would round them to one type. An unsigned length wraps, so the bounds count too.
        for low, high in zip(self.lower, self.upper, strict=True):
            length = high - low
            valid = valid & jnp.all((high > low) & jnp.isfinite(length) & (length > 0.0))
        for _, value in self._dissipation_coefficients():
            valid = valid & jnp.all(jnp.isfinite(value) & (jnp.asarray(value) >= 0.0))
        return to_host(valid, bool)

    def _diffusive_dt(self) -> float | jax.Array:
        """Largest stable RK4 step for diffusion of the shortest grid wave."""
        k_squared = sum(
            (2.0 * math.pi * (points // 2) / (upper - lower)) ** 2
            for points, lower, upper in zip(self.shape, self.lower, self.upper, strict=True)
        )
        rate = jnp.maximum(self.resistivity, self.viscosity) * k_squared
        return to_host(jnp.where(rate > 0.0, RK4_REAL_LIMIT / rate, jnp.inf))

    def _stable_dt(self, state: ReducedMHDState) -> jax.Array:
        """Estimate the largest stable RK4 step for waves and diffusion.

        Each point is treated as a uniform flow ``v`` and field ``B``, whose
        waves have frequency ``k . (v +- B)``.
        """
        lengths = tuple(b - a for a, b in zip(self.lower, self.upper, strict=True))
        kx, ky = (
            2.0 * math.pi * (n // 3 if self.dealiasing == "two_thirds" else n // 2) / length
            for n, length in zip(self.shape, lengths, strict=True)
        )
        phi_x, phi_y = gradient(stream_function(state.omega, lengths=lengths), lengths=lengths)
        psi_x, psi_y = gradient(state.psi, lengths=lengths)
        rate = jnp.maximum(
            kx * jnp.abs(phi_y + psi_y) + ky * jnp.abs(phi_x + psi_x),
            kx * jnp.abs(phi_y - psi_y) + ky * jnp.abs(phi_x - psi_x),
        ).max()
        return jnp.minimum(RK4_IMAGINARY_LIMIT / rate, self._diffusive_dt())

    def run_ensemble(self, equilibria: Sequence[Equilibrium]) -> EnsembleResult:
        """Run independent initial conditions in parallel over devices."""
        return run_ensemble(self, equilibria)

    def _print_setup(self, console: Console, device_count: int) -> None:
        console.rule("[bold cyan]MHX reduced-MHD simulation")
        table = Table(show_header=False, box=None)
        table.add_column("Setting", style="cyan")
        table.add_column("Value")
        table.add_row("Grid", f"{self.shape[0]} x {self.shape[1]}")
        table.add_row("Integrator", self.integrator)
        table.add_row("Time", f"0 to {self.t_end:g} in {self.steps} steps")
        table.add_row("Resistivity", f"{self.resistivity:g}")
        table.add_row("Viscosity", f"{self.viscosity:g}")
        table.add_row("Devices", str(device_count))
        console.print(table)

    def _config(self, device_count: int) -> dict[str, object]:
        return {
            "model": "reduced_mhd",
            "shape": list(self.shape),
            "lower": list(self.lower),
            "upper": list(self.upper),
            "equilibrium": component_record(self.equilibrium),
            "terms": [component_record(term) for term in self.terms],
            "resistivity": self.resistivity,
            "viscosity": self.viscosity,
            "dt": self.dt,
            "t_end": self.t_end,
            "steps": self.steps,
            "save_every": self.save_every,
            "integrator": self.integrator,
            "dealiasing": self.dealiasing,
            "solver": {
                "rtol": self.solver.rtol,
                "atol": self.solver.atol,
                "nonlinear_max_steps": self.solver.nonlinear_max_steps,
                "linear_restart": self.solver.linear_restart,
                "linear_max_restarts": self.solver.linear_max_restarts,
                "preconditioner": self.solver.preconditioner,
            },
            "diagnostics": {
                "quantities": list(self.diagnostics.quantities),
                "mode": list(self.diagnostics.mode),
                "fit_time_window": (
                    list(self.diagnostics.fit_time_window)
                    if self.diagnostics.fit_time_window is not None
                    else None
                ),
                "plugin_modules": list(self.diagnostics.plugin_modules),
                "plugin_entry_point_groups": list(self.diagnostics.plugin_entry_point_groups),
            },
            "device_count": device_count,
            "platform": jax.default_backend(),
            "x64": bool(jax.config.x64_enabled),
        }

"""Diagnostics for reduced-MHD states and trajectories."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from mhx._checks import is_traced, to_host
from mhx.numerics.spectral import parseval_weight, spectral_wavenumbers
from mhx.state import ReducedMHDState, ReducedMHDTrajectory

DIAGNOSTICS_ENTRY_POINT_GROUP = "mhx.diagnostics"


@dataclass(frozen=True)
class DiagnosticContext:
    """Inputs shared by reduced-MHD trajectory diagnostics."""

    trajectory: ReducedMHDTrajectory
    initial_state: ReducedMHDState
    lengths: tuple[float, float]
    mode: tuple[int, int]
    fit_time_window: tuple[float, float] | None


@dataclass(frozen=True)
class DiagnosticSpec:
    """Metadata and callable for one named reduced-MHD diagnostic."""

    name: str
    description: str
    output_keys: tuple[str, ...]
    compute: Callable[[DiagnosticContext], dict[str, Any]]
    figure: Callable[[DiagnosticContext, dict[str, Any], Path], dict[str, str | Path]] | None = (
        None
    )


class DiagnosticsRegistry:
    """Registry for config-selectable reduced-MHD diagnostics."""

    def __init__(self) -> None:
        self._items: dict[str, DiagnosticSpec] = {}

    def register(self, spec: DiagnosticSpec) -> None:
        """Register a diagnostic specification by name."""
        if spec.name in self._items:
            raise ValueError(f"diagnostic already registered: {spec.name}")
        self._items[spec.name] = spec

    def get(self, name: str) -> DiagnosticSpec:
        """Return a diagnostic specification, raising a clear error if absent."""
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items))
            raise KeyError(f"unknown diagnostic {name!r}; available: {available}") from exc

    def names(self) -> tuple[str, ...]:
        """Return registered diagnostic names in deterministic order."""
        return tuple(sorted(self._items))

    def metadata(self) -> tuple[dict[str, Any], ...]:
        """Return JSON-compatible diagnostic metadata."""
        return tuple(
            {
                "name": spec.name,
                "description": spec.description,
                "output_keys": list(spec.output_keys),
                "has_figure": spec.figure is not None,
            }
            for spec in (self._items[name] for name in self.names())
        )

    def compute(
        self,
        names: tuple[str, ...],
        context: DiagnosticContext,
    ) -> dict[str, Any]:
        """Compute selected diagnostics and merge their output dictionaries."""
        diagnostics: dict[str, Any] = {"diagnostic_quantities": list(names)}
        for name in names:
            diagnostics.update(self.get(name).compute(context))
        return diagnostics

    def write_figures(
        self,
        names: tuple[str, ...],
        context: DiagnosticContext,
        diagnostics: dict[str, Any],
        figure_dir: str | Path,
    ) -> dict[str, Path]:
        """Write selected diagnostic figures and return paths by figure key."""
        output_dir = Path(figure_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        figures: dict[str, Path] = {}
        for name in names:
            spec = self.get(name)
            if spec.figure is None:
                continue
            for key, path in spec.figure(context, diagnostics, output_dir).items():
                figures[key] = Path(path)
        return figures


def _mode_energy(field: Array, *, lengths: tuple[float, float], power: int) -> Array:
    """Return ``0.5 <sum_k (k^2)^power |field_k|^2>`` without the mean.

    The sum counts the highest mode of an even grid with its ``k^2``, as the
    Laplacian of the equations does. A first derivative of that mode is zero, so
    squared gradients would leave it out.
    """
    field = jnp.asarray(field)
    if field.ndim != 2 or len(lengths) != 2:
        raise ValueError(
            f"expected a two-dimensional field and 2 lengths, got {field.ndim} and {len(lengths)}"
        )
    kx = spectral_wavenumbers(field.shape[0], lengths[0])[:, None]
    ky = spectral_wavenumbers(field.shape[1], lengths[1])[: field.shape[1] // 2 + 1]
    k_squared = (kx**2 + ky**2).at[0, 0].set(1.0)
    weight = (parseval_weight(field.shape) * k_squared**power).at[0, 0].set(0.0)
    modes = jnp.fft.rfft2(field, norm="forward")
    return 0.5 * jnp.sum(weight * (modes.real**2 + modes.imag**2))


def magnetic_energy(state: ReducedMHDState, *, lengths: tuple[float, float]) -> Array:
    r"""Return mean magnetic perturbation energy ``0.5 <ψ j_z>``, without the mean of ψ.

    The continuum form is ``0.5 <|∇ψ|²>``. Sampled gradients miss the highest
    mode of an even grid.
    """
    return _mode_energy(state.psi, lengths=lengths, power=1)


def kinetic_energy(state: ReducedMHDState, *, lengths: tuple[float, float]) -> Array:
    r"""Return mean kinetic energy ``-0.5 <φ ω>``, without the mean of ω.

    The continuum form is ``0.5 <|∇φ|²>``. Sampled gradients miss the highest
    mode of an even grid.
    """
    return _mode_energy(state.omega, lengths=lengths, power=-1)


def total_energy(state: ReducedMHDState, *, lengths: tuple[float, float]) -> Array:
    """Return reduced-MHD magnetic plus kinetic energy."""
    return magnetic_energy(state, lengths=lengths) + kinetic_energy(state, lengths=lengths)


def magnetic_divergence_linf(state: ReducedMHDState, *, lengths: tuple[float, float]) -> Array:
    r"""Return ``||∇·B_\perp||_∞`` for ``B_\perp=(∂_yψ,-∂_xψ)``."""
    psi = jnp.asarray(state.psi)
    kx = spectral_wavenumbers(psi.shape[0], lengths[0]).reshape((-1, 1))
    ky = spectral_wavenumbers(psi.shape[1], lengths[1])[: psi.shape[1] // 2 + 1].reshape((1, -1))
    psi_hat = jnp.fft.rfftn(psi)
    div_hat = (1j * kx) * (1j * ky) * psi_hat - (1j * ky) * (1j * kx) * psi_hat
    div_b = jnp.fft.irfftn(div_hat, s=psi.shape)
    return jnp.max(jnp.abs(div_b))


def check_resolved_mode(mode: tuple[int, int], shape: tuple[int, ...]) -> None:
    """Raise ``ValueError`` if ``mode`` exceeds the Nyquist index of ``shape``."""
    if any(abs(index) > points // 2 for index, points in zip(mode, shape, strict=True)):
        raise ValueError(f"mode {tuple(mode)} is not resolved on a {shape} grid")


def mode_amplitude(state: ReducedMHDState, *, mode: tuple[int, int]) -> Array:
    """Return the absolute normalized Fourier amplitude of ``psi`` for a mode."""
    check_resolved_mode(mode, state.psi.shape)
    nx, ny = state.psi.shape[-2:]
    psi_hat = jnp.fft.rfftn(state.psi) / state.psi.size
    # A real field has |c(-k)| = |c(k)|; fold modes past the half spectrum.
    kx, ky = mode[0] % nx, mode[1] % ny
    if ky > ny // 2:
        kx, ky = (-mode[0]) % nx, (-mode[1]) % ny
    return jnp.abs(psi_hat[kx, ky])


def reconnected_flux_amplitude(state: ReducedMHDState, *, mode: tuple[int, int]) -> Array:
    r"""Return a real-harmonic reconnected-flux proxy for a Fourier mode.

    ``mode_amplitude`` returns the normalized complex FFT coefficient
    ``|\hat\psi_k|``. This helper adds it over both signs of both mode numbers,
    so that it recovers the physical amplitude ``A`` used in Rutherford
    island-width estimates for ``A \cos(k\cdot x)`` (two coefficients ``A/2``),
    for the seed ``A \cos(k_x x) \cos(k_y y)`` (four ``A/4``), and for the mean
    and the shortest grid wave (one ``A``).
    """
    mode_x, mode_y = mode
    points_x, points_y = state.psi.shape
    # +k and -k, and both signs of the y index; equal grid modes count once.
    modes = {
        (x % points_x, y % points_y): (x, y) for x in (mode_x, -mode_x) for y in (mode_y, -mode_y)
    }
    return sum(mode_amplitude(state, mode=item) for item in modes.values())


def rutherford_island_full_width(
    reconnected_flux: float | Array,
    *,
    magnetic_shear: float,
) -> Array:
    r"""Return the local Rutherford magnetic-island full width.

    The local constant-shear estimate is

    ``W = 4 sqrt(|\psi_1| / |B_y'(0)|)``,

    where ``\psi_1`` is the reconnecting flux perturbation at the resonant
    surface and ``B_y'(0)`` is the equilibrium reconnecting-field shear.  The
    function is a diagnostic convention, not a substitute for resolving an
    island separatrix in a production nonlinear run.
    """
    if magnetic_shear <= 0.0:
        raise ValueError("magnetic_shear must be positive")
    return 4.0 * jnp.sqrt(jnp.abs(reconnected_flux) / magnetic_shear)


def island_width_from_mode(
    state: ReducedMHDState,
    *,
    mode: tuple[int, int],
    magnetic_shear: float,
) -> Array:
    """Return the Rutherford full-width proxy from a saved Fourier mode."""
    return rutherford_island_full_width(
        reconnected_flux_amplitude(state, mode=mode),
        magnetic_shear=magnetic_shear,
    )


def trajectory_mode_amplitude(
    trajectory: ReducedMHDTrajectory,
    *,
    mode: tuple[int, int],
) -> Array:
    """Return a saved trajectory's mode-amplitude time series."""
    return jnp.asarray(
        [mode_amplitude(state, mode=mode) for state in _iter_states(trajectory.states)]
    )


def fit_exponential_growth(times: Array, amplitudes: Array) -> Array:
    r"""Fit ``amplitude ≈ A exp(γ t)`` to the positive samples and return ``γ``.

    A sample of zero has no logarithm and is left out. The result is NaN if
    fewer than two samples remain.
    """
    if times.shape[0] < 2:
        raise ValueError("at least two samples are required for a growth-rate fit")
    used = ~(amplitudes <= 0.0)  # NaN samples stay, so that a failed run gives NaN
    count = jnp.maximum(jnp.sum(used), 1)
    log_amplitudes = jnp.log(jnp.where(used, amplitudes, 1.0))
    centered_time = jnp.where(used, times - jnp.sum(times * used) / count, 0.0)
    denominator = jnp.sum(centered_time**2)
    enough = jnp.sum(used) > 1
    slope = jnp.sum(centered_time * log_amplitudes) / jnp.where(enough, denominator, 1.0)
    return jnp.where(enough, slope, jnp.nan)


def select_fit_window(
    times: Array,
    amplitudes: Array,
    *,
    window: tuple[float, float] | None,
) -> tuple[Array, Array]:
    """Select samples inside an inclusive fit-time window."""
    if window is None:
        return times, amplitudes
    start, stop = window
    if stop <= start:
        raise ValueError("fit window stop must exceed start")
    mask = (times >= start) & (times <= stop)
    return times[mask], amplitudes[mask]


def trajectory_energies(
    trajectory: ReducedMHDTrajectory,
    *,
    lengths: tuple[float, float],
) -> dict[str, Array]:
    """Return energy time series for a saved trajectory."""
    magnetic = jnp.asarray(
        [magnetic_energy(state, lengths=lengths) for state in _iter_states(trajectory.states)]
    )
    kinetic = jnp.asarray(
        [kinetic_energy(state, lengths=lengths) for state in _iter_states(trajectory.states)]
    )
    return {
        "time": trajectory.times,
        "magnetic": magnetic,
        "kinetic": kinetic,
        "total": magnetic + kinetic,
    }


def compute_reduced_mhd_diagnostics(
    trajectory: ReducedMHDTrajectory,
    *,
    initial_state: ReducedMHDState,
    lengths: tuple[float, float],
    quantities: tuple[str, ...],
    mode: tuple[int, int],
    fit_time_window: tuple[float, float] | None,
    registry: DiagnosticsRegistry | None = None,
    plugin_modules: tuple[str, ...] = (),
    plugin_entry_point_groups: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compute selected reduced-MHD diagnostics through the registry API."""
    diagnostic_registry = registry or default_diagnostics_registry()
    if plugin_entry_point_groups:
        load_diagnostics_entry_points(diagnostic_registry, plugin_entry_point_groups)
    if plugin_modules:
        load_diagnostics_plugin_modules(diagnostic_registry, plugin_modules)
    context = DiagnosticContext(
        trajectory=trajectory,
        initial_state=initial_state,
        lengths=lengths,
        mode=mode,
        fit_time_window=fit_time_window,
    )
    return diagnostic_registry.compute(quantities, context)


def load_diagnostics_plugin_modules(
    registry: DiagnosticsRegistry,
    module_names: tuple[str, ...],
) -> DiagnosticsRegistry:
    """Load user diagnostics plugins exposing ``register_diagnostics(registry)``."""
    for module_name in module_names:
        module = _import_user_module(module_name)
        register = getattr(module, "register_diagnostics", None)
        if register is None:
            raise AttributeError(
                "diagnostics plugin module "
                f"{module_name!r} must define register_diagnostics(registry)"
            )
        register(registry)
    return registry


def load_diagnostics_entry_points(
    registry: DiagnosticsRegistry,
    groups: tuple[str, ...] = (DIAGNOSTICS_ENTRY_POINT_GROUP,),
) -> DiagnosticsRegistry:
    """Load installed diagnostic plugins from Python package entry-point groups.

    Each entry point must resolve either to a callable ``register(registry)``
    hook or to an object exposing ``register_diagnostics(registry)``.
    """
    for group in groups:
        for entry_point in _entry_points_for_group(group):
            plugin = entry_point.load()
            register = plugin if callable(plugin) else getattr(plugin, "register_diagnostics", None)
            if register is None:
                raise AttributeError(
                    f"diagnostics entry point {entry_point.name!r} in group {group!r} "
                    "must be a callable register(registry) hook or expose "
                    "register_diagnostics(registry)"
                )
            register(registry)
    return registry


def _entry_points_for_group(group: str):
    entry_points = importlib_metadata.entry_points()
    if hasattr(entry_points, "select"):
        return entry_points.select(group=group)
    return entry_points.get(group, ())


def _import_user_module(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        cwd = str(Path.cwd())
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError:
            module_path = Path.cwd().joinpath(*module_name.split(".")).with_suffix(".py")
            if not module_path.exists():
                raise
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module


def default_diagnostics_registry() -> DiagnosticsRegistry:
    """Return the built-in reduced-MHD diagnostics registry."""
    registry = DiagnosticsRegistry()
    registry.register(
        DiagnosticSpec(
            name="energy",
            description="Initial/final magnetic, kinetic, and total reduced-MHD energies.",
            output_keys=(
                "initial_total_energy",
                "final_total_energy",
                "final_magnetic_energy",
                "final_kinetic_energy",
            ),
            compute=_energy_diagnostics,
        )
    )
    registry.register(
        DiagnosticSpec(
            name="mode_growth",
            description="Fourier-mode amplitude and exponential growth/decay fit.",
            output_keys=(
                "diagnostic_mode",
                "fit_time_window",
                "fit_sample_count",
                "initial_mode_amplitude",
                "final_mode_amplitude",
                "gamma_fit",
            ),
            compute=_mode_growth_diagnostics,
        )
    )
    registry.register(
        DiagnosticSpec(
            name="divergence_error",
            description="Final spectral divergence error of B_perp = (d_y psi, -d_x psi).",
            output_keys=("final_magnetic_divergence_linf",),
            compute=_divergence_error_diagnostics,
        )
    )
    return registry


def _energy_diagnostics(context: DiagnosticContext) -> dict[str, Any]:
    # Only the final energies are reported, so the other saved states are left out.
    final = jax.tree.map(lambda leaf: leaf[-1:], context.trajectory)
    energies = trajectory_energies(final, lengths=context.lengths)
    return {
        "initial_total_energy": to_host(
            total_energy(context.initial_state, lengths=context.lengths)
        ),
        "final_total_energy": to_host(energies["total"][-1]),
        "final_magnetic_energy": to_host(energies["magnetic"][-1]),
        "final_kinetic_energy": to_host(energies["kinetic"][-1]),
    }


def _mode_growth_diagnostics(context: DiagnosticContext) -> dict[str, Any]:
    amplitudes = trajectory_mode_amplitude(context.trajectory, mode=context.mode)
    fit_times, fit_amplitudes = select_fit_window(
        context.trajectory.times,
        amplitudes,
        window=context.fit_time_window,
    )
    gamma_fit = (
        to_host(fit_exponential_growth(fit_times, fit_amplitudes))
        if fit_times.shape[0] > 1
        else math.nan
    )
    # Without a fit the rate is None. A traced run returns NaN, which has a fixed type.
    if not is_traced(amplitudes) and not math.isfinite(gamma_fit):
        gamma_fit = None
    return {
        "diagnostic_mode": list(context.mode),
        "fit_time_window": (
            None if context.fit_time_window is None else list(context.fit_time_window)
        ),
        "fit_sample_count": to_host(jnp.sum(fit_amplitudes > 0.0)),
        "initial_mode_amplitude": to_host(
            mode_amplitude(context.initial_state, mode=context.mode)
        ),
        "final_mode_amplitude": to_host(amplitudes[-1]),
        "gamma_fit": gamma_fit,
    }


def _divergence_error_diagnostics(context: DiagnosticContext) -> dict[str, Any]:
    final_state = ReducedMHDState(
        psi=context.trajectory.states.psi[-1],
        omega=context.trajectory.states.omega[-1],
    )
    return {
        "final_magnetic_divergence_linf": to_host(
            magnetic_divergence_linf(final_state, lengths=context.lengths)
        )
    }


def _iter_states(states: ReducedMHDState):
    for index in range(states.psi.shape[0]):
        yield ReducedMHDState(psi=states.psi[index], omega=states.omega[index])


def bilinear_sample_periodic(
    field: jnp.ndarray,
    points: jnp.ndarray,
    lengths: tuple[float, float],
    lower: tuple[float, float] = (0.0, 0.0),
) -> jnp.ndarray:
    """Bilinearly interpolate a 2D periodic ``field`` at ``points`` (differentiable in JAX)."""
    nx, ny = field.shape
    fx = (points[:, 0] - lower[0]) / lengths[0] * nx - 0.5
    fy = (points[:, 1] - lower[1]) / lengths[1] * ny - 0.5
    x0 = jnp.floor(fx).astype(jnp.int32)
    y0 = jnp.floor(fy).astype(jnp.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    tx = fx - x0
    ty = fy - y0
    x0 = x0 % nx
    x1 = x1 % nx
    y0 = y0 % ny
    y1 = y1 % ny
    return (
        (1.0 - tx) * (1.0 - ty) * field[x0, y0]
        + tx * (1.0 - ty) * field[x1, y0]
        + (1.0 - tx) * ty * field[x0, y1]
        + tx * ty * field[x1, y1]
    )


def make_probe_grid(
    center: tuple[float, float], grid: Any, extent: int = 4, spacing: float = 2.0
) -> jnp.ndarray:
    """Return a ``(2*extent + 1)^2`` probe grid around ``center``."""
    dx, dy = grid.spacing
    offsets_x = jnp.arange(-extent, extent + 1) * spacing * dx
    offsets_y = jnp.arange(-extent, extent + 1) * spacing * dy
    ox, oy = jnp.meshgrid(offsets_x, offsets_y, indexing="ij")
    return jnp.stack([center[0] + ox.ravel(), center[1] + oy.ravel()], axis=-1)


def make_full_probe_grid(grid: Any, n: int = 10) -> jnp.ndarray:
    """Return an ``n x n`` probe grid spanning most of the periodic box."""
    lower_x, lower_y = grid.lower
    fraction = jnp.linspace(0.08, 0.92, n)
    ox, oy = jnp.meshgrid(fraction, fraction, indexing="ij")
    return jnp.stack(
        [lower_x + ox.ravel() * grid.lengths[0], lower_y + oy.ravel() * grid.lengths[1]],
        axis=-1,
    )


def add_probe_noise(
    probes_clean: jnp.ndarray, noise_rel: float, seed: int
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Add per-channel Gaussian noise and return ``(obs, clean, probes_sigma)``.

    ``probes_sigma`` is ``noise_rel`` times each channel's standard deviation (or
    ``1e-3`` times it when ``noise_rel == 0`` so readings keep a sensible weight).
    """
    probes_sigma = (noise_rel or 1.0e-3) * jnp.maximum(
        jnp.std(probes_clean, axis=(0, 1)), 1.0e-12
    )
    if noise_rel == 0.0:
        return probes_clean, probes_clean, probes_sigma
    key = jax.random.PRNGKey(seed)
    noise = probes_sigma[None, None, :] * jax.random.normal(key, probes_clean.shape)
    return probes_clean + noise, probes_clean, probes_sigma


def print_parameter_scan_table(
    name: str, values: Any, losses: Any, true_value: float
) -> None:
    """Print a parameter-vs-loss scan table and the value attaining minimum loss."""
    i_min = int(jnp.argmin(jnp.asarray(losses)))
    print(f"\n--- Scan: {name} vs Loss ---")
    print(f"{'value':>12s} {'loss':>14s}")
    for v, loss_val in zip(values, losses, strict=False):
        print(f"{v:12.6g} {loss_val:14.6e}")
    print(f"Minimum loss at {name} = {values[i_min]:.6g} (true value {true_value:.6g})")

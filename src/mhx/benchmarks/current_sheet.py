"""Periodic current-sheet eigenvalue validation artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mhx.config import MeshConfig
from mhx.diagnostics import (
    detect_flux_critical_points,
    kinetic_energy,
    magnetic_energy,
    reconnected_flux_amplitude,
    rutherford_island_full_width,
)
from mhx.equations.reduced_mhd import (
    current_density,
    linearized_reduced_mhd_operator,
    reduced_mhd_rhs,
)
from mhx.grids import CartesianGrid
from mhx.io import write_artifact_manifest, write_manifest
from mhx.physics import CosineTearingEquilibrium, PeriodicDoubleHarrisEquilibrium
from mhx.plotting import (
    plot_current_density_gif,
    plot_double_harris_convergence,
    plot_double_harris_nonlinear_growth,
    plot_double_harris_seeded_long_run,
    plot_flux_gif,
    plot_nonlinear_current_sheet_bridge,
    plot_periodic_current_sheet_spectrum,
    plot_periodic_current_sheet_timedomain,
)
from mhx.state import (
    ReducedMHDParams,
    ReducedMHDState,
    ReducedMHDTrajectory,
    flatten_reduced_mhd_state,
    unflatten_reduced_mhd_state,
)
from mhx.time_integrators import evolve_rk4

PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA = (
    "mhx.validation.periodic_current_sheet_eigenvalue.v1"
)
PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA = (
    "mhx.validation.periodic_current_sheet_timedomain.v1"
)
PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA = (
    "mhx.validation.periodic_current_sheet_nonlinear_bridge.v1"
)
PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA = (
    "mhx.validation.periodic_double_harris_nonlinear_growth.v1"
)
PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA = (
    "mhx.validation.periodic_double_harris_seeded_long_run.v1"
)
PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA = (
    "mhx.validation.periodic_double_harris_convergence.v1"
)
PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA = (
    "mhx.validation.periodic_double_harris_parameter_sweep.v1"
)
PERIODIC_DOUBLE_HARRIS_PROMOTION_SCHEMA = (
    "mhx.validation.periodic_double_harris_promotion.v1"
)
DOUBLE_HARRIS_README_MEDIA_MIN_T_END = 30.0
DOUBLE_HARRIS_README_RELEASE_T_END = 160.0
DOUBLE_HARRIS_README_RELEASE_SAVE_EVERY = 100
DOUBLE_HARRIS_README_RELEASE_FIT_WINDOW = (0.0, 16.0)
DOUBLE_HARRIS_CI_FAST_T_END = 10.0
DOUBLE_HARRIS_CI_FAST_SAVE_EVERY = 100
DOUBLE_HARRIS_CI_FAST_FIT_WINDOW = (0.0, 6.0)
DOUBLE_HARRIS_CI_FAST_MIN_MAX_GROWTH_FACTOR = 1.2
DOUBLE_HARRIS_CI_FAST_DURATION_LABEL = "ci_fast"
DOUBLE_HARRIS_README_RELEASE_DURATION_LABEL = "readme_release_media"


@dataclass(frozen=True)
class PeriodicCurrentSheetEigenvalueResult:
    """Tiny dense-spectrum validation around a periodic current-sheet equilibrium."""

    matrix: np.ndarray
    eigenvalues: np.ndarray
    selected_eigenvalue: complex
    selected_eigenvector: np.ndarray
    selected_residual_norm: float
    gauge_residual_norms: dict[str, float]
    gauge_mode_count: int
    max_real_part: float
    max_non_gauge_real_part: float
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicCurrentSheetTimeDomainResult:
    """Time-domain replay of one periodic current-sheet JVP eigenmode."""

    times: np.ndarray
    amplitudes: np.ndarray
    exact_amplitudes: np.ndarray
    relative_state_error: np.ndarray
    selected_eigenvalue: float
    fitted_decay_rate: float
    relative_decay_rate_error: float
    selected_residual_norm: float
    initial_state: ReducedMHDState
    final_state: ReducedMHDState
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicCurrentSheetNonlinearBridgeResult:
    """Differentiability bridge for the nonlinear reduced-MHD RK4 time map."""

    epsilons: np.ndarray
    relative_errors: np.ndarray
    convergence_order: float
    tangent_norm: float
    finest_relative_error: float
    perturbation: ReducedMHDState
    tangent_final: ReducedMHDState
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicDoubleHarrisNonlinearGrowthResult:
    """Nonlinear replay of an unstable periodic double-Harris eigenmode."""

    matrix: np.ndarray
    eigenvalues: np.ndarray
    selected_eigenvalue: complex
    selected_eigenvector: np.ndarray
    selected_residual_norm: float
    time: np.ndarray
    perturbation_norm: np.ndarray
    expected_perturbation_norm: np.ndarray
    fitted_growth_rate: float
    relative_growth_error: float
    growth_factor: float
    base_initial_state: ReducedMHDState
    base_final_state: ReducedMHDState
    perturbed_final_state: ReducedMHDState
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicDoubleHarrisSeededLongRunResult:
    """Resolution-oriented nonlinear replay of a seeded periodic double-Harris sheet."""

    time: np.ndarray
    perturbation_norm: np.ndarray
    reconnected_flux: np.ndarray
    seed_mode_reconnected_flux: np.ndarray
    rutherford_island_width: np.ndarray
    dominant_flux_mode_x: np.ndarray
    dominant_flux_mode_y: np.ndarray
    magnetic_energy: np.ndarray
    kinetic_energy: np.ndarray
    total_energy: np.ndarray
    current_density_linf: np.ndarray
    x_point_count: np.ndarray
    o_point_count: np.ndarray
    fitted_early_growth_rate: float
    early_growth_factor: float
    max_growth_factor: float
    reconnected_flux_amplification: float
    island_width_amplification: float
    base_trajectory: ReducedMHDTrajectory
    perturbed_trajectory: ReducedMHDTrajectory
    base_initial_state: ReducedMHDState
    perturbed_initial_state: ReducedMHDState
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicDoubleHarrisConvergenceResult:
    """Resolution/time-step sweep for seeded periodic double-Harris evidence."""

    case_kind: np.ndarray
    resolution: np.ndarray
    dt: np.ndarray
    samples: np.ndarray
    fitted_early_growth_rate: np.ndarray
    early_growth_factor: np.ndarray
    max_growth_factor: np.ndarray
    reconnected_flux_amplification: np.ndarray
    island_width_amplification: np.ndarray
    relative_energy_increase: np.ndarray
    max_current_density_linf: np.ndarray
    max_kinetic_energy: np.ndarray
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicDoubleHarrisParameterSweepResult:
    """Parameter sweep for seeded periodic double-Harris nonlinear response."""

    sweep_axis: str
    case_index: np.ndarray
    case_label: np.ndarray
    mode_x: np.ndarray
    mode_y: np.ndarray
    width: np.ndarray
    resistivity: np.ndarray
    viscosity: np.ndarray
    dt: np.ndarray
    t_end: np.ndarray
    save_every: np.ndarray
    samples: np.ndarray
    passed: np.ndarray
    fitted_early_growth_rate: np.ndarray
    early_growth_factor: np.ndarray
    max_growth_factor: np.ndarray
    reconnected_flux_amplification: np.ndarray
    seed_mode_reconnected_flux_amplification: np.ndarray
    island_width_amplification: np.ndarray
    relative_energy_increase: np.ndarray
    max_current_density_linf: np.ndarray
    max_kinetic_energy: np.ndarray
    max_x_point_count: np.ndarray
    max_o_point_count: np.ndarray
    growth_rate_spread: float
    max_growth_spread: float
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


@dataclass(frozen=True)
class PeriodicDoubleHarrisPromotionAssessment:
    """Promotion-boundary assessment for seeded periodic double-Harris evidence."""

    run_dir: Path
    promotion_ready: bool
    diagnostics: dict[str, Any]
    validation: dict[str, Any]


def double_harris_seeded_long_run_presets() -> dict[str, dict[str, Any]]:
    """Return named duration presets for seeded double-Harris media workflows."""
    return {
        "readme_release_media": {
            "duration_label": DOUBLE_HARRIS_README_RELEASE_DURATION_LABEL,
            "t_end": DOUBLE_HARRIS_README_RELEASE_T_END,
            "save_every": DOUBLE_HARRIS_README_RELEASE_SAVE_EVERY,
            "fit_window": DOUBLE_HARRIS_README_RELEASE_FIT_WINDOW,
            "documented_minimum_t_end": DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
        },
        "ci_fast": {
            "duration_label": DOUBLE_HARRIS_CI_FAST_DURATION_LABEL,
            "t_end": DOUBLE_HARRIS_CI_FAST_T_END,
            "save_every": DOUBLE_HARRIS_CI_FAST_SAVE_EVERY,
            "fit_window": DOUBLE_HARRIS_CI_FAST_FIT_WINDOW,
            "min_max_growth_factor": DOUBLE_HARRIS_CI_FAST_MIN_MAX_GROWTH_FACTOR,
            "documented_minimum_t_end": DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
        },
    }


def run_periodic_current_sheet_eigenvalue_validation(
    *,
    shape: tuple[int, int] = (8, 8),
    amplitude: float = 1.0,
    resistivity: float = 2.0e-2,
    viscosity: float = 2.0e-2,
    gauge_eigenvalue_radius: float = 1.0e-9,
    max_spurious_growth: float = 1.0e-9,
    min_diffusive_decay_fraction: float = 0.25,
    max_selected_residual_norm: float = 1.0e-9,
    max_gauge_residual_norm: float = 1.0e-10,
) -> PeriodicCurrentSheetEigenvalueResult:
    r"""Solve a tiny dense JVP spectrum around ``ψ₀=A cos(y)``.

    This is deliberately not advertised as an FKR growth-rate benchmark. It is
    a stricter bridge between analytic JVP gates and future tearing calculations:
    the test assembles the flattened nonzero-equilibrium reduced-MHD operator,
    checks the two gauge/mean modes, solves the complete dense spectrum on a
    tiny grid, and verifies that the non-gauge spectrum is damped rather than
    showing spurious positive growth.
    """
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    base = CosineTearingEquilibrium(perturbation_amplitude=0.0).initial_state(grid)
    base = ReducedMHDState(psi=amplitude * base.psi, omega=base.omega)
    params = ReducedMHDParams(resistivity=resistivity, viscosity=viscosity)
    operator = linearized_reduced_mhd_operator(base, params, lengths=grid.lengths)
    matrix = _dense_matrix(operator)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)

    non_gauge_mask = np.abs(eigenvalues) > gauge_eigenvalue_radius
    if not np.any(non_gauge_mask):
        raise RuntimeError("periodic current-sheet spectrum has no non-gauge modes")
    non_gauge_indices = np.flatnonzero(non_gauge_mask)
    selected_index = int(non_gauge_indices[np.argmax(eigenvalues[non_gauge_mask].real)])
    selected_eigenvalue = complex(eigenvalues[selected_index])
    selected_eigenvector = np.asarray(eigenvectors[:, selected_index])
    selected_residual_norm = _dense_eigen_residual(
        matrix,
        selected_eigenvector,
        selected_eigenvalue,
    )

    gauge_residual_norms = _gauge_residuals(operator, grid.shape)
    gauge_mode_count = int(np.count_nonzero(~non_gauge_mask))
    max_real_part = float(np.max(eigenvalues.real))
    max_non_gauge_real_part = float(np.max(eigenvalues[non_gauge_mask].real))
    kmin_squared = min((2.0 * np.pi / length) ** 2 for length in grid.lengths)
    max_allowed_non_gauge_real_part = (
        -min_diffusive_decay_fraction * min(resistivity, viscosity) * kmin_squared
    )
    checks = {
        "constant_flux_gauge_mode_residual_small": (
            gauge_residual_norms["constant_flux"] <= max_gauge_residual_norm
        ),
        "constant_vorticity_gauge_mode_residual_small": (
            gauge_residual_norms["constant_vorticity"] <= max_gauge_residual_norm
        ),
        "at_least_two_gauge_modes_detected": gauge_mode_count >= 2,
        "no_spurious_positive_growth": max_real_part <= max_spurious_growth,
        "non_gauge_modes_are_damped": (
            max_non_gauge_real_part <= max_allowed_non_gauge_real_part
        ),
        "selected_dense_eigenpair_residual_small": (
            selected_residual_norm <= max_selected_residual_norm
        ),
    }
    diagnostics = {
        "schema": PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA,
        "shape": list(shape),
        "equilibrium": "psi0 = A cos(2π y / Ly), omega0 = 0",
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "operator_size": int(matrix.shape[0]),
        "gauge_eigenvalue_radius": gauge_eigenvalue_radius,
        "gauge_mode_count": gauge_mode_count,
        "gauge_residual_norms": gauge_residual_norms,
        "selected_eigenvalue": {
            "real": float(selected_eigenvalue.real),
            "imag": float(selected_eigenvalue.imag),
        },
        "selected_residual_norm": selected_residual_norm,
        "max_real_part": max_real_part,
        "max_non_gauge_real_part": max_non_gauge_real_part,
        "max_allowed_non_gauge_real_part": max_allowed_non_gauge_real_part,
        "references": {
            "scope": (
                "Dense tiny-grid spectrum of the periodic current-sheet JVP; "
                "a conservative stability/operator gate, not an FKR growth claim."
            ),
            "next_validation_step": (
                "Calibrated FKR/Coppi tearing benchmarks require a documented "
                "asymptotic equilibrium, boundary conditions, and resolution study."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_current_sheet_eigenvalue.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "gauge_eigenvalue_radius": gauge_eigenvalue_radius,
            "max_spurious_growth": max_spurious_growth,
            "min_diffusive_decay_fraction": min_diffusive_decay_fraction,
            "max_selected_residual_norm": max_selected_residual_norm,
            "max_gauge_residual_norm": max_gauge_residual_norm,
            "max_allowed_non_gauge_real_part": max_allowed_non_gauge_real_part,
        },
        "diagnostics": diagnostics,
    }
    return PeriodicCurrentSheetEigenvalueResult(
        matrix=matrix,
        eigenvalues=eigenvalues,
        selected_eigenvalue=selected_eigenvalue,
        selected_eigenvector=selected_eigenvector,
        selected_residual_norm=selected_residual_norm,
        gauge_residual_norms=gauge_residual_norms,
        gauge_mode_count=gauge_mode_count,
        max_real_part=max_real_part,
        max_non_gauge_real_part=max_non_gauge_real_part,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_current_sheet_timedomain_validation(
    *,
    shape: tuple[int, int] = (8, 8),
    amplitude: float = 1.0,
    resistivity: float = 2.0e-2,
    viscosity: float = 2.0e-2,
    dt: float = 5.0e-2,
    t_end: float = 5.0,
    save_every: int = 5,
    real_eigenvalue_imag_tolerance: float = 1.0e-8,
    min_decay_rate: float = 1.0e-3,
    max_selected_residual_norm: float = 1.0e-9,
    max_relative_state_error: float = 1.0e-8,
    max_relative_decay_rate_error: float = 1.0e-8,
) -> PeriodicCurrentSheetTimeDomainResult:
    r"""Replay a real decaying eigenmode of the periodic current-sheet JVP.

    The benchmark assembles the same dense matrix-free JVP operator used by the
    spectrum gate, selects the least-damped real non-gauge eigenmode, advances
    ``dq/dt=Lq`` with RK4, and compares the trajectory to
    ``q(t)=\exp(\lambda t)q(0)``. This validates the time-domain path without
    claiming a nonlinear FKR/Coppi tearing result.
    """
    _validate_timedomain_inputs(
        shape=shape,
        dt=dt,
        t_end=t_end,
        save_every=save_every,
        real_eigenvalue_imag_tolerance=real_eigenvalue_imag_tolerance,
        min_decay_rate=min_decay_rate,
        max_selected_residual_norm=max_selected_residual_norm,
        max_relative_state_error=max_relative_state_error,
        max_relative_decay_rate_error=max_relative_decay_rate_error,
    )
    spectrum = run_periodic_current_sheet_eigenvalue_validation(
        shape=shape,
        amplitude=amplitude,
        resistivity=resistivity,
        viscosity=viscosity,
        max_selected_residual_norm=max_selected_residual_norm,
    )
    eigenvalues, eigenvectors = np.linalg.eig(spectrum.matrix)
    selected_index = _select_real_decaying_eigenpair(
        eigenvalues,
        imag_tolerance=real_eigenvalue_imag_tolerance,
        min_decay_rate=min_decay_rate,
    )
    selected_eigenvalue_complex = complex(eigenvalues[selected_index])
    selected_eigenvalue = float(selected_eigenvalue_complex.real)
    selected_vector = np.asarray(eigenvectors[:, selected_index].real, dtype=np.float64)
    selected_vector /= np.linalg.norm(selected_vector.ravel())
    selected_residual_norm = _dense_eigen_residual(
        spectrum.matrix,
        selected_vector,
        selected_eigenvalue,
    )
    steps = round(t_end / dt)
    times, states = _rk4_linear_replay(
        spectrum.matrix,
        selected_vector,
        dt=dt,
        steps=steps,
        save_every=save_every,
    )
    exact_states = np.exp(selected_eigenvalue * times)[:, None] * selected_vector[None, :]
    amplitudes = np.linalg.norm(states, axis=1)
    exact_amplitudes = np.linalg.norm(exact_states, axis=1)
    relative_state_error = np.linalg.norm(states - exact_states, axis=1) / np.maximum(
        exact_amplitudes,
        1.0e-300,
    )
    fitted_decay_rate = float(np.polyfit(times, np.log(amplitudes), 1)[0])
    relative_decay_rate_error = abs(
        (fitted_decay_rate - selected_eigenvalue) / selected_eigenvalue
    )
    checks = {
        "spectrum_gate_passes": bool(spectrum.validation["passed"]),
        "selected_mode_is_real_and_decaying": (
            abs(selected_eigenvalue_complex.imag) <= real_eigenvalue_imag_tolerance
            and selected_eigenvalue <= -min_decay_rate
        ),
        "selected_dense_eigenpair_residual_small": (
            selected_residual_norm <= max_selected_residual_norm
        ),
        "rk4_replay_matches_exact_exponential": (
            float(np.max(relative_state_error)) <= max_relative_state_error
        ),
        "fitted_decay_rate_matches_eigenvalue": (
            relative_decay_rate_error <= max_relative_decay_rate_error
        ),
        "amplitude_decays": bool(amplitudes[-1] < amplitudes[0]),
    }
    diagnostics = {
        "schema": PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA,
        "shape": list(shape),
        "equilibrium": "psi0 = A cos(2π y / Ly), omega0 = 0",
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "dt": dt,
        "t_end": t_end,
        "save_every": save_every,
        "steps": steps,
        "selected_eigenvalue": selected_eigenvalue,
        "fitted_decay_rate": fitted_decay_rate,
        "relative_decay_rate_error": relative_decay_rate_error,
        "selected_residual_norm": selected_residual_norm,
        "max_relative_state_error": float(np.max(relative_state_error)),
        "initial_amplitude": float(amplitudes[0]),
        "final_amplitude": float(amplitudes[-1]),
        "references": {
            "scope": (
                "Linear time-domain replay of the periodic reduced-MHD JVP; "
                "a solver/operator bridge, not a nonlinear tearing benchmark."
            ),
            "equation": "dq/dt = L q, q(t)=exp(lambda t) q(0)",
            "review_use": (
                "This gate catches mismatches between assembled linear operators, "
                "RK4 time stepping, and eigenmode diagnostics before nonlinear runs."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_current_sheet_timedomain.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "real_eigenvalue_imag_tolerance": real_eigenvalue_imag_tolerance,
            "min_decay_rate": min_decay_rate,
            "max_selected_residual_norm": max_selected_residual_norm,
            "max_relative_state_error": max_relative_state_error,
            "max_relative_decay_rate_error": max_relative_decay_rate_error,
        },
        "diagnostics": diagnostics,
    }
    initial_state = unflatten_reduced_mhd_state(selected_vector, shape)
    final_state = unflatten_reduced_mhd_state(states[-1], shape)
    return PeriodicCurrentSheetTimeDomainResult(
        times=times,
        amplitudes=amplitudes,
        exact_amplitudes=exact_amplitudes,
        relative_state_error=relative_state_error,
        selected_eigenvalue=selected_eigenvalue,
        fitted_decay_rate=fitted_decay_rate,
        relative_decay_rate_error=relative_decay_rate_error,
        selected_residual_norm=selected_residual_norm,
        initial_state=initial_state,
        final_state=final_state,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_current_sheet_nonlinear_bridge_validation(
    *,
    shape: tuple[int, int] = (8, 8),
    amplitude: float = 1.0,
    resistivity: float = 2.0e-2,
    viscosity: float = 2.0e-2,
    dt: float = 2.0e-2,
    steps: int = 8,
    save_every: int = 2,
    epsilons: tuple[float, ...] = (1.0e-2, 5.0e-3, 2.5e-3, 1.25e-3),
    min_convergence_order: float = 1.8,
    max_finest_relative_error: float = 1.0e-7,
) -> PeriodicCurrentSheetNonlinearBridgeResult:
    r"""Validate the nonlinear RK4 time-map derivative around a current sheet.

    This benchmark compares the JAX JVP of the complete saved-trajectory map
    ``\Phi(q_0)`` to centered finite differences of nonlinear trajectories:

    ``[\Phi(q_0+\epsilon p)-\Phi(q_0-\epsilon p)]/(2\epsilon)``.

    For smooth reduced-MHD RHS terms and x64 arithmetic, the centered
    finite-difference error should converge as ``O(epsilon**2)`` until roundoff.
    """
    _validate_nonlinear_bridge_inputs(
        shape=shape,
        dt=dt,
        steps=steps,
        save_every=save_every,
        epsilons=epsilons,
        min_convergence_order=min_convergence_order,
        max_finest_relative_error=max_finest_relative_error,
    )
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    base = CosineTearingEquilibrium(perturbation_amplitude=0.0).initial_state(grid)
    base = ReducedMHDState(psi=amplitude * base.psi, omega=base.omega)
    perturbation = _normalized_bridge_perturbation(grid)
    params = ReducedMHDParams(resistivity=resistivity, viscosity=viscosity)

    def rhs(state: ReducedMHDState) -> ReducedMHDState:
        return reduced_mhd_rhs(state, params, lengths=grid.lengths)

    def flattened_trajectory(state: ReducedMHDState) -> jnp.ndarray:
        trajectory = evolve_rk4(
            state,
            rhs,
            dt=dt,
            steps=steps,
            save_every=save_every,
        )
        return jnp.concatenate(
            (
                jnp.ravel(trajectory.states.psi),
                jnp.ravel(trajectory.states.omega),
            )
        )

    _, tangent = jax.jvp(flattened_trajectory, (base,), (perturbation,))
    tangent_norm = _array_norm(tangent)
    relative_errors = []
    for epsilon in epsilons:
        plus = ReducedMHDState(
            psi=base.psi + epsilon * perturbation.psi,
            omega=base.omega + epsilon * perturbation.omega,
        )
        minus = ReducedMHDState(
            psi=base.psi - epsilon * perturbation.psi,
            omega=base.omega - epsilon * perturbation.omega,
        )
        finite_difference = (
            flattened_trajectory(plus) - flattened_trajectory(minus)
        ) / (2.0 * epsilon)
        relative_errors.append(_array_norm(finite_difference - tangent) / tangent_norm)
    epsilon_array = np.asarray(epsilons, dtype=np.float64)
    error_array = np.asarray(relative_errors, dtype=np.float64)
    convergence_order = float(np.polyfit(np.log(epsilon_array), np.log(error_array), 1)[0])
    finest_relative_error = float(error_array[-1])
    saved_count = steps // min(save_every, steps)
    final_split = shape[0] * shape[1]
    tangent_final_vector = np.asarray(tangent[-2 * final_split :])
    tangent_final = unflatten_reduced_mhd_state(jnp.asarray(tangent_final_vector), shape)
    checks = {
        "finite_positive_errors": bool(np.all(np.isfinite(error_array) & (error_array > 0.0))),
        "errors_decrease_with_epsilon": bool(np.all(np.diff(error_array) < 0.0)),
        "centered_difference_is_second_order": convergence_order >= min_convergence_order,
        "finest_error_within_tolerance": (
            finest_relative_error <= max_finest_relative_error
        ),
        "nonzero_tangent": tangent_norm > 0.0,
    }
    diagnostics = {
        "schema": PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA,
        "shape": list(shape),
        "equilibrium": "psi0 = A cos(2π y / Ly), omega0 = 0",
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "dt": dt,
        "steps": steps,
        "save_every": save_every,
        "saved_samples": saved_count,
        "epsilons": list(epsilon_array),
        "relative_errors": list(error_array),
        "convergence_order": convergence_order,
        "tangent_norm": tangent_norm,
        "finest_relative_error": finest_relative_error,
        "references": {
            "scope": (
                "Nonlinear reduced-MHD trajectory-map differentiability gate "
                "around a periodic current sheet."
            ),
            "equation": (
                "Centered finite differences of the nonlinear RK4 map must "
                "converge to the JAX JVP tangent at second order."
            ),
            "review_use": (
                "This is the validation layer needed before differentiable "
                "inverse design, adjoints, and neural-ODE training on solver data."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_current_sheet_nonlinear_bridge.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "min_convergence_order": min_convergence_order,
            "max_finest_relative_error": max_finest_relative_error,
        },
        "diagnostics": diagnostics,
    }
    return PeriodicCurrentSheetNonlinearBridgeResult(
        epsilons=epsilon_array,
        relative_errors=error_array,
        convergence_order=convergence_order,
        tangent_norm=tangent_norm,
        finest_relative_error=finest_relative_error,
        perturbation=perturbation,
        tangent_final=tangent_final,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_double_harris_nonlinear_growth_validation(
    *,
    shape: tuple[int, int] = (48, 6),
    width: float = 0.4,
    amplitude: float = 1.0,
    resistivity: float = 5.0e-3,
    viscosity: float = 5.0e-3,
    perturbation_amplitude: float = 1.0e-6,
    dt: float = 1.0e-2,
    t_end: float = 10.0,
    save_every: int = 50,
    gauge_eigenvalue_radius: float = 1.0e-9,
    min_linear_growth_rate: float = 5.0e-2,
    min_nonlinear_growth_factor: float = 2.0,
    max_relative_growth_error: float = 1.0e-3,
    max_relative_grid_error: float = 5.0e-2,
    max_selected_residual_norm: float = 1.0e-9,
    max_selected_eigenvalue_imag: float = 1.0e-8,
) -> PeriodicDoubleHarrisNonlinearGrowthResult:
    r"""Validate nonlinear growth from an unstable double-Harris eigenmode.

    The gate closes the gap left by the stable cosine-current-sheet checks. It
    builds a periodic double-Harris current sheet, assembles the dense
    matrix-free reduced-MHD Jacobian, selects the most unstable real eigenmode,
    then advances two full nonlinear trajectories: the base sheet and the base
    sheet plus a small eigenmode perturbation. The measured difference norm must
    grow exponentially at the eigenvalue.

    Two conditions make this a test of tearing. A steady source, equal to minus
    the right-hand side of the base sheet, holds the sheet against its own
    resistive decay; without it diffusion widens the sheet and lowers the growth
    rate during the run. The eigenvalue must also change by less than
    ``max_relative_grid_error`` when the number of points across the sheet is
    doubled.
    """
    _validate_double_harris_growth_inputs(
        shape=shape,
        width=width,
        amplitude=amplitude,
        resistivity=resistivity,
        viscosity=viscosity,
        perturbation_amplitude=perturbation_amplitude,
        dt=dt,
        t_end=t_end,
        save_every=save_every,
        min_linear_growth_rate=min_linear_growth_rate,
        min_nonlinear_growth_factor=min_nonlinear_growth_factor,
        max_relative_growth_error=max_relative_growth_error,
        max_relative_grid_error=max_relative_grid_error,
        max_selected_residual_norm=max_selected_residual_norm,
        max_selected_eigenvalue_imag=max_selected_eigenvalue_imag,
    )
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    base = PeriodicDoubleHarrisEquilibrium(
        width=width,
        amplitude=amplitude,
    ).initial_state(grid)
    params = ReducedMHDParams(resistivity=resistivity, viscosity=viscosity)
    operator = linearized_reduced_mhd_operator(base, params, lengths=grid.lengths)
    matrix = _dense_matrix(operator)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    selected_index = _select_unstable_eigenpair(
        eigenvalues,
        gauge_eigenvalue_radius=gauge_eigenvalue_radius,
        min_growth_rate=min_linear_growth_rate,
    )
    selected_eigenvalue = complex(eigenvalues[selected_index])
    selected_eigenvector = np.asarray(eigenvectors[:, selected_index].real, dtype=np.float64)
    selected_eigenvector /= np.linalg.norm(selected_eigenvector.ravel())
    selected_residual_norm = _dense_eigen_residual(
        matrix,
        selected_eigenvector,
        selected_eigenvalue,
    )
    fine_grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(2 * shape[0], shape[1])))
    fine_base = PeriodicDoubleHarrisEquilibrium(
        width=width,
        amplitude=amplitude,
    ).initial_state(fine_grid)
    fine_eigenvalues, fine_eigenvectors = np.linalg.eig(
        _dense_matrix(linearized_reduced_mhd_operator(fine_base, params, lengths=fine_grid.lengths))
    )
    fine_eigenvalue = complex(fine_eigenvalues[np.argmax(fine_eigenvalues.real)])
    fine_growth_rate = fine_eigenvalue.real
    fine_mode_overlap = _fine_mode_overlap(
        selected_eigenvector,
        fine_eigenvectors[:, np.abs(fine_eigenvalues - fine_eigenvalue) < 1.0e-6],
        shape,
    )
    # The ratio has no meaning when the fine grid is stable.
    relative_grid_error = (
        abs(selected_eigenvalue.real / fine_growth_rate - 1.0) if fine_growth_rate > 0.0 else None
    )
    perturbation = unflatten_reduced_mhd_state(jnp.asarray(selected_eigenvector), shape)
    perturbed_initial = ReducedMHDState(
        psi=base.psi + perturbation_amplitude * perturbation.psi,
        omega=base.omega + perturbation_amplitude * perturbation.omega,
    )

    base_rhs = reduced_mhd_rhs(base, params, lengths=grid.lengths)

    def rhs(state: ReducedMHDState) -> ReducedMHDState:
        value = reduced_mhd_rhs(state, params, lengths=grid.lengths)
        return ReducedMHDState(
            psi=value.psi - base_rhs.psi,
            omega=value.omega - base_rhs.omega,
        )

    steps = round(t_end / dt)
    base_trajectory = evolve_rk4(
        base,
        rhs,
        dt=dt,
        steps=steps,
        save_every=save_every,
    )
    perturbed_trajectory = evolve_rk4(
        perturbed_initial,
        rhs,
        dt=dt,
        steps=steps,
        save_every=save_every,
    )
    time, perturbation_norm = _trajectory_difference_norms(
        base,
        base_trajectory.times,
        base_trajectory.states,
        perturbed_initial,
        perturbed_trajectory.states,
        perturbation_amplitude=perturbation_amplitude,
    )
    fitted_growth_rate = float(np.polyfit(time, np.log(perturbation_norm), 1)[0])
    expected_growth = perturbation_norm[0] * np.exp(selected_eigenvalue.real * time)
    relative_growth_error = abs(
        (fitted_growth_rate - selected_eigenvalue.real) / selected_eigenvalue.real
    )
    growth_factor = float(perturbation_norm[-1] / perturbation_norm[0])
    base_final = ReducedMHDState(
        psi=base_trajectory.states.psi[-1],
        omega=base_trajectory.states.omega[-1],
    )
    perturbed_final = ReducedMHDState(
        psi=perturbed_trajectory.states.psi[-1],
        omega=perturbed_trajectory.states.omega[-1],
    )
    checks = {
        "finite_spectrum_and_history": bool(
            np.isfinite(eigenvalues.real).all()
            and np.isfinite(eigenvalues.imag).all()
            and np.isfinite(perturbation_norm).all()
        ),
        "unstable_linear_mode_found": selected_eigenvalue.real >= min_linear_growth_rate,
        "selected_eigenvalue_is_real": abs(selected_eigenvalue.imag)
        <= max_selected_eigenvalue_imag,
        "selected_dense_eigenpair_residual_small": (
            selected_residual_norm <= max_selected_residual_norm
        ),
        "linear_growth_rate_is_grid_converged": (
            relative_grid_error is not None and relative_grid_error <= max_relative_grid_error
        ),
        "fine_grid_mode_is_the_selected_mode": (
            fine_mode_overlap >= 0.9
            and abs(fine_eigenvalue.imag) <= max_selected_eigenvalue_imag
        ),
        "nonlinear_difference_grows": growth_factor >= min_nonlinear_growth_factor,
        "fitted_growth_rate_positive": fitted_growth_rate > 0.0,
        "fitted_growth_matches_frozen_linear_mode": (
            relative_growth_error <= max_relative_growth_error
        ),
    }
    diagnostics = {
        "schema": PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA,
        "shape": list(shape),
        "equilibrium": (
            "periodic double Harris: By=A[tanh((x-Lx/4)/a)-"
            "tanh((x-3Lx/4)/a)-1]"
        ),
        "width": width,
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "perturbation_amplitude": perturbation_amplitude,
        "dt": dt,
        "t_end": t_end,
        "save_every": save_every,
        "steps": steps,
        "samples": int(time.size),
        "selected_eigenvalue": {
            "real": float(selected_eigenvalue.real),
            "imag": float(selected_eigenvalue.imag),
        },
        "selected_residual_norm": selected_residual_norm,
        "fitted_growth_rate": fitted_growth_rate,
        "relative_growth_error": float(relative_growth_error),
        "fine_grid_growth_rate": fine_growth_rate,
        "relative_grid_error": relative_grid_error,
        "fine_mode_overlap": fine_mode_overlap,
        "growth_factor": growth_factor,
        "initial_perturbation_norm": float(perturbation_norm[0]),
        "final_perturbation_norm": float(perturbation_norm[-1]),
        "references": {
            "scope": (
                "Nonlinear periodic reduced-MHD growth gate for an unstable "
                "double-Harris current sheet held by a steady source. The linear "
                "rate is compared on doubling nx at fixed ny; the run stops in the "
                "linear phase, so it is not a Rutherford or plasmoid result."
            ),
            "literature": (
                "Harris-sheet tearing follows the FKR/Coppi current-sheet "
                "instability picture; long thin Sweet-Parker sheets transition "
                "to the Loureiro-Schekochihin-Cowley plasmoid regime."
            ),
            "claim_boundary": (
                "The gate demonstrates positive nonlinear growth from a dense "
                "unstable eigenmode. Publication claims still require resolution, "
                "duration, seed, and aspect-ratio sweeps."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_double_harris_nonlinear_growth.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "gauge_eigenvalue_radius": gauge_eigenvalue_radius,
            "min_linear_growth_rate": min_linear_growth_rate,
            "min_nonlinear_growth_factor": min_nonlinear_growth_factor,
            "max_relative_growth_error": max_relative_growth_error,
            "max_relative_grid_error": max_relative_grid_error,
            "max_selected_residual_norm": max_selected_residual_norm,
            "max_selected_eigenvalue_imag": max_selected_eigenvalue_imag,
        },
        "diagnostics": diagnostics,
    }
    return PeriodicDoubleHarrisNonlinearGrowthResult(
        matrix=matrix,
        eigenvalues=eigenvalues,
        selected_eigenvalue=selected_eigenvalue,
        selected_eigenvector=selected_eigenvector,
        selected_residual_norm=selected_residual_norm,
        time=time,
        perturbation_norm=perturbation_norm,
        expected_perturbation_norm=expected_growth,
        fitted_growth_rate=fitted_growth_rate,
        relative_growth_error=float(relative_growth_error),
        growth_factor=growth_factor,
        base_initial_state=base,
        base_final_state=base_final,
        perturbed_final_state=perturbed_final,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_double_harris_seeded_long_run_validation(
    *,
    shape: tuple[int, int] = (64, 64),
    width: float = 0.4,
    amplitude: float = 1.0,
    resistivity: float = 5.0e-3,
    viscosity: float = 5.0e-3,
    perturbation_amplitude: float = 1.0e-3,
    perturbation_mode: tuple[int, int] = (2, 1),
    dt: float = 1.0e-2,
    t_end: float = DOUBLE_HARRIS_README_RELEASE_T_END,
    save_every: int = DOUBLE_HARRIS_README_RELEASE_SAVE_EVERY,
    fit_window: tuple[float, float] = DOUBLE_HARRIS_README_RELEASE_FIT_WINDOW,
    duration_label: str | None = None,
    min_saved_samples: int = 8,
    min_early_growth_rate: float = 5.0e-2,
    min_early_growth_factor: float = 1.5,
    min_max_growth_factor: float = 2.0,
    min_reconnected_flux_amplification: float = 1.05,
    min_island_width_amplification: float = 1.05,
    max_relative_energy_increase: float = 1.0e-8,
) -> PeriodicDoubleHarrisSeededLongRunResult:
    r"""Run a longer seeded periodic double-Harris nonlinear replay.

    Unlike :func:`run_periodic_double_harris_nonlinear_growth_validation`, this
    benchmark does not assemble a dense Jacobian and does not require the whole
    trajectory to follow a frozen linear eigenvalue. It is a scalable nonlinear
    evidence run: the base sheet and a seeded sheet are advanced at the requested
    resolution, an early-time exponential window is fitted, and the full saved
    trajectory is checked for finite fields, dissipative total-energy behavior,
    and sustained resolved current-sheet diagnostics.
    """
    _validate_double_harris_seeded_long_run_inputs(
        shape=shape,
        width=width,
        amplitude=amplitude,
        resistivity=resistivity,
        viscosity=viscosity,
        perturbation_amplitude=perturbation_amplitude,
        perturbation_mode=perturbation_mode,
        dt=dt,
        t_end=t_end,
        save_every=save_every,
        fit_window=fit_window,
        min_saved_samples=min_saved_samples,
        min_early_growth_rate=min_early_growth_rate,
        min_early_growth_factor=min_early_growth_factor,
        min_max_growth_factor=min_max_growth_factor,
        min_reconnected_flux_amplification=min_reconnected_flux_amplification,
        min_island_width_amplification=min_island_width_amplification,
        max_relative_energy_increase=max_relative_energy_increase,
    )
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    resolved_duration_label = _resolve_double_harris_duration_label(
        t_end=t_end,
        duration_label=duration_label,
    )
    base_initial = PeriodicDoubleHarrisEquilibrium(
        width=width,
        amplitude=amplitude,
    ).initial_state(grid)
    perturbed_initial = PeriodicDoubleHarrisEquilibrium(
        width=width,
        amplitude=amplitude,
        perturbation_amplitude=perturbation_amplitude,
        perturbation_mode=perturbation_mode,
    ).initial_state(grid)
    params = ReducedMHDParams(resistivity=resistivity, viscosity=viscosity)

    def rhs(state: ReducedMHDState) -> ReducedMHDState:
        return reduced_mhd_rhs(state, params, lengths=grid.lengths)

    steps = round(t_end / dt)
    base_trajectory = evolve_rk4(
        base_initial,
        rhs,
        dt=dt,
        steps=steps,
        save_every=save_every,
    )
    perturbed_trajectory = evolve_rk4(
        perturbed_initial,
        rhs,
        dt=dt,
        steps=steps,
        save_every=save_every,
    )
    time, perturbation_norm = _trajectory_difference_norms(
        base_initial,
        base_trajectory.times,
        base_trajectory.states,
        perturbed_initial,
        perturbed_trajectory.states,
        perturbation_amplitude=perturbation_amplitude,
    )
    energies = _trajectory_energy_and_current_histories(
        perturbed_initial,
        perturbed_trajectory.states,
        lengths=grid.lengths,
    )
    magnetic_shear = abs(amplitude) / width
    reconnection = _trajectory_reconnection_histories(
        base_initial,
        base_trajectory.states,
        perturbed_initial,
        perturbed_trajectory.states,
        lengths=grid.lengths,
        mode=perturbation_mode,
        magnetic_shear=magnetic_shear,
    )
    fit_mask = (time >= fit_window[0]) & (time <= fit_window[1])
    fit_time = time[fit_mask]
    fit_norm = perturbation_norm[fit_mask]
    fitted_early_growth_rate = float(np.polyfit(fit_time, np.log(fit_norm), 1)[0])
    early_growth_factor = float(fit_norm[-1] / fit_norm[0])
    max_growth_factor = float(np.max(perturbation_norm) / perturbation_norm[0])
    reconnected_flux_amplification = _history_amplification(
        reconnection["reconnected_flux"]
    )
    island_width_amplification = _history_amplification(
        reconnection["rutherford_island_width"]
    )
    initial_energy = float(energies["total"][0])
    relative_energy_increase = float(
        max(0.0, np.max(energies["total"]) - initial_energy) / max(initial_energy, 1.0e-300)
    )
    checks = {
        "finite_histories": bool(
            np.isfinite(perturbation_norm).all()
            and np.isfinite(energies["magnetic"]).all()
            and np.isfinite(energies["kinetic"]).all()
            and np.isfinite(energies["total"]).all()
            and np.isfinite(energies["current_density_linf"]).all()
            and np.isfinite(reconnection["reconnected_flux"]).all()
            and np.isfinite(reconnection["rutherford_island_width"]).all()
        ),
        "full_duration_reached": bool(time[-1] >= t_end - 0.5 * dt),
        "enough_saved_samples": bool(time.size >= min_saved_samples),
        "readme_release_media_duration_exceeds_documented_minimum": bool(
            resolved_duration_label != DOUBLE_HARRIS_README_RELEASE_DURATION_LABEL
            or t_end >= DOUBLE_HARRIS_README_MEDIA_MIN_T_END
        ),
        "short_duration_is_labeled_fast": bool(
            t_end >= DOUBLE_HARRIS_README_MEDIA_MIN_T_END
            or resolved_duration_label
            in {DOUBLE_HARRIS_CI_FAST_DURATION_LABEL, "fast_validation"}
        ),
        "early_growth_positive": fitted_early_growth_rate >= min_early_growth_rate,
        "early_difference_grows": early_growth_factor >= min_early_growth_factor,
        "nonlinear_difference_reaches_visible_growth": max_growth_factor >= min_max_growth_factor,
        "reconnected_flux_amplifies": (
            reconnected_flux_amplification >= min_reconnected_flux_amplification
        ),
        "island_width_amplifies": (
            island_width_amplification >= min_island_width_amplification
        ),
        "total_energy_is_dissipative": relative_energy_increase <= max_relative_energy_increase,
    }
    diagnostics = {
        "schema": PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA,
        "shape": list(shape),
        "equilibrium": "periodic_double_harris",
        "width": width,
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "perturbation_amplitude": perturbation_amplitude,
        "perturbation_mode": list(perturbation_mode),
        "dt": dt,
        "t_end": t_end,
        "save_every": save_every,
        "duration_label": resolved_duration_label,
        "documented_readme_media_min_t_end": DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
        "readme_release_media_grade": bool(
            resolved_duration_label == DOUBLE_HARRIS_README_RELEASE_DURATION_LABEL
        ),
        "ci_fast_duration": bool(
            resolved_duration_label == DOUBLE_HARRIS_CI_FAST_DURATION_LABEL
        ),
        "steps": steps,
        "samples": int(time.size),
        "fit_window": list(fit_window),
        "fitted_early_growth_rate": fitted_early_growth_rate,
        "early_growth_factor": early_growth_factor,
        "max_growth_factor": max_growth_factor,
        "magnetic_shear_proxy": magnetic_shear,
        "reconnected_flux_proxy": (
            "sum over (+-m, +-n) of |FFT(delta psi)| at the dominant low nonzero mode, "
            "where delta psi is seeded minus base flux"
        ),
        "seed_mode_reconnected_flux_proxy": (
            "sum over (+-m, +-n) of |FFT(delta psi)| at the configured perturbation mode"
        ),
        "rutherford_island_width_proxy": (
            "W=4 sqrt(|psi_1|/|B_y'|) with |B_y'| approximated by |A|/a "
            "for the periodic double-Harris sheet"
        ),
        "initial_reconnected_flux": float(reconnection["reconnected_flux"][0]),
        "max_reconnected_flux": float(np.max(reconnection["reconnected_flux"])),
        "reconnected_flux_amplification": reconnected_flux_amplification,
        "seed_mode_reconnected_flux_amplification": _history_amplification(
            reconnection["seed_mode_reconnected_flux"]
        ),
        "initial_rutherford_island_width": float(
            reconnection["rutherford_island_width"][0]
        ),
        "max_rutherford_island_width": float(
            np.max(reconnection["rutherford_island_width"])
        ),
        "island_width_amplification": island_width_amplification,
        "max_x_point_count": int(np.max(reconnection["x_point_count"])),
        "max_o_point_count": int(np.max(reconnection["o_point_count"])),
        "initial_total_energy": initial_energy,
        "final_total_energy": float(energies["total"][-1]),
        "relative_energy_increase": relative_energy_increase,
        "max_kinetic_energy": float(np.max(energies["kinetic"])),
        "max_current_density_linf": float(np.max(energies["current_density_linf"])),
        "references": {
            "scope": (
                "Longer seeded nonlinear reduced-MHD replay at scalable grid size. "
                "This is stronger than a dense tiny-grid eigenmode replay, but it is "
                "still a validation artifact until duration, resolution, seed, and "
                "aspect-ratio sweeps are completed."
            ),
            "literature": (
                "Anchored to Harris-sheet tearing and plasmoid-current-sheet "
                "validation practice; the command supplies histories and movies "
                "needed before FKR/Coppi or Sweet-Parker/plasmoid claims."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_double_harris_seeded_long_run.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "min_saved_samples": min_saved_samples,
            "documented_readme_media_min_t_end": DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
            "min_early_growth_rate": min_early_growth_rate,
            "min_early_growth_factor": min_early_growth_factor,
            "min_max_growth_factor": min_max_growth_factor,
            "min_reconnected_flux_amplification": min_reconnected_flux_amplification,
            "min_island_width_amplification": min_island_width_amplification,
            "max_relative_energy_increase": max_relative_energy_increase,
        },
        "diagnostics": diagnostics,
    }
    return PeriodicDoubleHarrisSeededLongRunResult(
        time=time,
        perturbation_norm=perturbation_norm,
        reconnected_flux=reconnection["reconnected_flux"],
        seed_mode_reconnected_flux=reconnection["seed_mode_reconnected_flux"],
        rutherford_island_width=reconnection["rutherford_island_width"],
        dominant_flux_mode_x=reconnection["dominant_flux_mode_x"],
        dominant_flux_mode_y=reconnection["dominant_flux_mode_y"],
        magnetic_energy=energies["magnetic"],
        kinetic_energy=energies["kinetic"],
        total_energy=energies["total"],
        current_density_linf=energies["current_density_linf"],
        x_point_count=reconnection["x_point_count"],
        o_point_count=reconnection["o_point_count"],
        fitted_early_growth_rate=fitted_early_growth_rate,
        early_growth_factor=early_growth_factor,
        max_growth_factor=max_growth_factor,
        reconnected_flux_amplification=reconnected_flux_amplification,
        island_width_amplification=island_width_amplification,
        base_trajectory=base_trajectory,
        perturbed_trajectory=perturbed_trajectory,
        base_initial_state=base_initial,
        perturbed_initial_state=perturbed_initial,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_double_harris_convergence_validation(
    *,
    resolutions: tuple[int, ...] = (16, 24),
    dt_values: tuple[float, ...] = (2.0e-2, 1.0e-2),
    reference_resolution: int = 16,
    width: float = 0.4,
    amplitude: float = 1.0,
    resistivity: float = 5.0e-3,
    viscosity: float = 5.0e-3,
    perturbation_amplitude: float = 1.0e-3,
    perturbation_mode: tuple[int, int] = (2, 1),
    reference_dt: float = 1.0e-2,
    t_end: float = 8.0,
    save_interval: float = 1.0,
    fit_window: tuple[float, float] = (0.0, 4.0),
    min_saved_samples: int = 5,
    min_early_growth_rate: float = 1.0e-3,
    min_early_growth_factor: float = 1.01,
    min_max_growth_factor: float = 1.05,
    max_relative_energy_increase: float = 1.0e-8,
    max_relative_growth_rate_spread: float = 1.5,
    max_relative_max_growth_spread: float = 3.0,
    max_relative_flux_amplification_spread: float = 3.0,
    max_relative_width_amplification_spread: float = 3.0,
) -> PeriodicDoubleHarrisConvergenceResult:
    """Run a deterministic tiny convergence sweep for seeded double-Harris replay."""
    _validate_double_harris_convergence_inputs(
        resolutions=resolutions,
        dt_values=dt_values,
        reference_resolution=reference_resolution,
        reference_dt=reference_dt,
        t_end=t_end,
        save_interval=save_interval,
        fit_window=fit_window,
        min_saved_samples=min_saved_samples,
        min_early_growth_rate=min_early_growth_rate,
        min_early_growth_factor=min_early_growth_factor,
        min_max_growth_factor=min_max_growth_factor,
        max_relative_energy_increase=max_relative_energy_increase,
        max_relative_growth_rate_spread=max_relative_growth_rate_spread,
        max_relative_max_growth_spread=max_relative_max_growth_spread,
        max_relative_flux_amplification_spread=max_relative_flux_amplification_spread,
        max_relative_width_amplification_spread=max_relative_width_amplification_spread,
    )
    cases: list[dict[str, Any]] = []
    for resolution in resolutions:
        save_every = _save_every_for_interval(reference_dt, save_interval)
        result = run_periodic_double_harris_seeded_long_run_validation(
            shape=(resolution, resolution),
            width=width,
            amplitude=amplitude,
            resistivity=resistivity,
            viscosity=viscosity,
            perturbation_amplitude=perturbation_amplitude,
            perturbation_mode=perturbation_mode,
            dt=reference_dt,
            t_end=t_end,
            save_every=save_every,
            fit_window=fit_window,
            min_saved_samples=min_saved_samples,
            min_early_growth_rate=min_early_growth_rate,
            min_early_growth_factor=min_early_growth_factor,
            min_max_growth_factor=min_max_growth_factor,
            max_relative_energy_increase=max_relative_energy_increase,
        )
        cases.append(
            _double_harris_convergence_case(
                "resolution",
                resolution=resolution,
                dt=reference_dt,
                save_every=save_every,
                result=result,
            )
        )
    for dt_value in dt_values:
        save_every = _save_every_for_interval(dt_value, save_interval)
        result = run_periodic_double_harris_seeded_long_run_validation(
            shape=(reference_resolution, reference_resolution),
            width=width,
            amplitude=amplitude,
            resistivity=resistivity,
            viscosity=viscosity,
            perturbation_amplitude=perturbation_amplitude,
            perturbation_mode=perturbation_mode,
            dt=dt_value,
            t_end=t_end,
            save_every=save_every,
            fit_window=fit_window,
            min_saved_samples=min_saved_samples,
            min_early_growth_rate=min_early_growth_rate,
            min_early_growth_factor=min_early_growth_factor,
            min_max_growth_factor=min_max_growth_factor,
            max_relative_energy_increase=max_relative_energy_increase,
        )
        cases.append(
            _double_harris_convergence_case(
                "timestep",
                resolution=reference_resolution,
                dt=dt_value,
                save_every=save_every,
                result=result,
            )
        )

    case_kind = np.asarray([case["case_kind"] for case in cases])
    resolution = np.asarray([case["resolution"] for case in cases], dtype=np.int64)
    dt = np.asarray([case["dt"] for case in cases], dtype=np.float64)
    samples = np.asarray([case["samples"] for case in cases], dtype=np.int64)
    growth_rate = np.asarray(
        [case["fitted_early_growth_rate"] for case in cases],
        dtype=np.float64,
    )
    early_growth = np.asarray(
        [case["early_growth_factor"] for case in cases],
        dtype=np.float64,
    )
    max_growth = np.asarray(
        [case["max_growth_factor"] for case in cases],
        dtype=np.float64,
    )
    flux_amplification = np.asarray(
        [case["reconnected_flux_amplification"] for case in cases],
        dtype=np.float64,
    )
    width_amplification = np.asarray(
        [case["island_width_amplification"] for case in cases],
        dtype=np.float64,
    )
    energy_increase = np.asarray(
        [case["relative_energy_increase"] for case in cases],
        dtype=np.float64,
    )
    max_current = np.asarray(
        [case["max_current_density_linf"] for case in cases],
        dtype=np.float64,
    )
    max_kinetic = np.asarray(
        [case["max_kinetic_energy"] for case in cases],
        dtype=np.float64,
    )
    resolution_mask = case_kind == "resolution"
    timestep_mask = case_kind == "timestep"
    resolution_growth_rate_spread = _relative_spread(growth_rate[resolution_mask])
    timestep_growth_rate_spread = _relative_spread(growth_rate[timestep_mask])
    resolution_max_growth_spread = _relative_spread(max_growth[resolution_mask])
    timestep_max_growth_spread = _relative_spread(max_growth[timestep_mask])
    resolution_flux_amplification_spread = _relative_spread(
        flux_amplification[resolution_mask]
    )
    timestep_flux_amplification_spread = _relative_spread(
        flux_amplification[timestep_mask]
    )
    resolution_width_amplification_spread = _relative_spread(
        width_amplification[resolution_mask]
    )
    timestep_width_amplification_spread = _relative_spread(
        width_amplification[timestep_mask]
    )
    checks = {
        "finite_case_metrics": bool(
            np.isfinite(growth_rate).all()
            and np.isfinite(early_growth).all()
            and np.isfinite(max_growth).all()
            and np.isfinite(flux_amplification).all()
            and np.isfinite(width_amplification).all()
            and np.isfinite(energy_increase).all()
            and np.isfinite(max_current).all()
            and np.isfinite(max_kinetic).all()
        ),
        "all_subcases_passed": all(case["passed"] for case in cases),
        "early_growth_positive": bool(np.all(growth_rate >= min_early_growth_rate)),
        "energy_dissipative": bool(np.all(energy_increase <= max_relative_energy_increase)),
        "resolution_growth_rate_spread_bounded": (
            resolution_growth_rate_spread <= max_relative_growth_rate_spread
        ),
        "timestep_growth_rate_spread_bounded": (
            timestep_growth_rate_spread <= max_relative_growth_rate_spread
        ),
        "resolution_max_growth_spread_bounded": (
            resolution_max_growth_spread <= max_relative_max_growth_spread
        ),
        "timestep_max_growth_spread_bounded": (
            timestep_max_growth_spread <= max_relative_max_growth_spread
        ),
        "resolution_flux_amplification_spread_bounded": (
            resolution_flux_amplification_spread
            <= max_relative_flux_amplification_spread
        ),
        "timestep_flux_amplification_spread_bounded": (
            timestep_flux_amplification_spread <= max_relative_flux_amplification_spread
        ),
        "resolution_width_amplification_spread_bounded": (
            resolution_width_amplification_spread
            <= max_relative_width_amplification_spread
        ),
        "timestep_width_amplification_spread_bounded": (
            timestep_width_amplification_spread <= max_relative_width_amplification_spread
        ),
    }
    diagnostics = {
        "schema": PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA,
        "equilibrium": "periodic_double_harris",
        "resolutions": list(resolutions),
        "dt_values": list(dt_values),
        "reference_resolution": reference_resolution,
        "reference_dt": reference_dt,
        "width": width,
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "perturbation_amplitude": perturbation_amplitude,
        "perturbation_mode": list(perturbation_mode),
        "t_end": t_end,
        "save_interval": save_interval,
        "fit_window": list(fit_window),
        "case_count": len(cases),
        "resolution_growth_rate_spread": resolution_growth_rate_spread,
        "timestep_growth_rate_spread": timestep_growth_rate_spread,
        "resolution_max_growth_spread": resolution_max_growth_spread,
        "timestep_max_growth_spread": timestep_max_growth_spread,
        "resolution_flux_amplification_spread": resolution_flux_amplification_spread,
        "timestep_flux_amplification_spread": timestep_flux_amplification_spread,
        "resolution_width_amplification_spread": resolution_width_amplification_spread,
        "timestep_width_amplification_spread": timestep_width_amplification_spread,
        "cases": cases,
        "references": {
            "scope": (
                "Tiny deterministic resolution/time-step sweep for the seeded "
                "periodic double-Harris replay. This promotes the single long-run "
                "validation into a convergence scaffold; production reconnection "
                "claims still require larger aspect-ratio, duration, seed, and "
                "resolution campaigns."
            ),
            "literature": (
                "Designed as a numerical-validation lane before Harris tearing, "
                "Rutherford, and plasmoid scaling comparisons are claimed."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_double_harris_convergence.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "min_saved_samples": min_saved_samples,
            "min_early_growth_rate": min_early_growth_rate,
            "min_early_growth_factor": min_early_growth_factor,
            "min_max_growth_factor": min_max_growth_factor,
            "max_relative_energy_increase": max_relative_energy_increase,
            "max_relative_growth_rate_spread": max_relative_growth_rate_spread,
            "max_relative_max_growth_spread": max_relative_max_growth_spread,
            "max_relative_flux_amplification_spread": (
                max_relative_flux_amplification_spread
            ),
            "max_relative_width_amplification_spread": (
                max_relative_width_amplification_spread
            ),
        },
        "diagnostics": diagnostics,
    }
    return PeriodicDoubleHarrisConvergenceResult(
        case_kind=case_kind,
        resolution=resolution,
        dt=dt,
        samples=samples,
        fitted_early_growth_rate=growth_rate,
        early_growth_factor=early_growth,
        max_growth_factor=max_growth,
        reconnected_flux_amplification=flux_amplification,
        island_width_amplification=width_amplification,
        relative_energy_increase=energy_increase,
        max_current_density_linf=max_current,
        max_kinetic_energy=max_kinetic,
        diagnostics=diagnostics,
        validation=validation,
    )


def run_periodic_double_harris_parameter_sweep_validation(
    *,
    shape: tuple[int, int] = (32, 32),
    sweep_axis: str = "width",
    modes: tuple[tuple[int, int], ...] = ((2, 1), (4, 1), (6, 1)),
    widths: tuple[float, ...] = (0.35, 0.4, 0.45),
    resistivities: tuple[float, ...] = (4.0e-3, 5.0e-3, 6.0e-3),
    viscosity_values: tuple[float, ...] | None = None,
    width: float = 0.4,
    amplitude: float = 1.0,
    resistivity: float = 5.0e-3,
    viscosity: float = 5.0e-3,
    perturbation_amplitude: float = 1.0e-3,
    perturbation_mode: tuple[int, int] = (2, 1),
    dt: float = 1.0e-2,
    t_end: float = 6.0,
    save_interval: float = 1.0,
    fit_window: tuple[float, float] = (0.0, 3.0),
    min_saved_samples: int = 5,
    min_early_growth_rate: float = 1.0e-3,
    min_early_growth_factor: float = 1.01,
    min_max_growth_factor: float = 1.05,
    min_reconnected_flux_amplification: float = 1.01,
    min_island_width_amplification: float = 1.01,
    max_relative_energy_increase: float = 1.0e-8,
    max_relative_growth_rate_spread: float = 10.0,
    max_relative_max_growth_spread: float = 20.0,
) -> PeriodicDoubleHarrisParameterSweepResult:
    """Run a small physical-parameter sweep for seeded double-Harris response.

    This gate is intentionally distinct from convergence: it checks that the
    nonlinear response diagnostics remain finite, dissipative, and visibly
    reconnecting over a deterministic family of seed modes, sheet widths, or
    resistivities. The spread limits are anomaly checks, not claims that these
    physically different cases should agree.
    """
    sweep_axis = sweep_axis.lower()
    _validate_double_harris_parameter_sweep_inputs(
        shape=shape,
        sweep_axis=sweep_axis,
        modes=modes,
        widths=widths,
        resistivities=resistivities,
        viscosity_values=viscosity_values,
        width=width,
        amplitude=amplitude,
        resistivity=resistivity,
        viscosity=viscosity,
        perturbation_amplitude=perturbation_amplitude,
        perturbation_mode=perturbation_mode,
        dt=dt,
        t_end=t_end,
        save_interval=save_interval,
        fit_window=fit_window,
        min_saved_samples=min_saved_samples,
        min_early_growth_rate=min_early_growth_rate,
        min_early_growth_factor=min_early_growth_factor,
        min_max_growth_factor=min_max_growth_factor,
        min_reconnected_flux_amplification=min_reconnected_flux_amplification,
        min_island_width_amplification=min_island_width_amplification,
        max_relative_energy_increase=max_relative_energy_increase,
        max_relative_growth_rate_spread=max_relative_growth_rate_spread,
        max_relative_max_growth_spread=max_relative_max_growth_spread,
    )
    cases: list[dict[str, Any]] = []
    save_every = _save_every_for_interval(dt, save_interval)
    if sweep_axis == "mode":
        sweep_specs = [
            (f"mode=({mode_x},{mode_y})", (mode_x, mode_y), width, resistivity, viscosity)
            for mode_x, mode_y in modes
        ]
    elif sweep_axis == "width":
        sweep_specs = [
            (f"width={case_width:g}", perturbation_mode, case_width, resistivity, viscosity)
            for case_width in widths
        ]
    else:
        case_viscosities = viscosity_values if viscosity_values is not None else resistivities
        sweep_specs = [
            (
                f"eta={case_resistivity:g},nu={case_viscosity:g}",
                perturbation_mode,
                width,
                case_resistivity,
                case_viscosity,
            )
            for case_resistivity, case_viscosity in zip(
                resistivities,
                case_viscosities,
                strict=True,
            )
        ]
    for label, case_mode, case_width, case_resistivity, case_viscosity in sweep_specs:
        result = run_periodic_double_harris_seeded_long_run_validation(
            shape=shape,
            width=case_width,
            amplitude=amplitude,
            resistivity=case_resistivity,
            viscosity=case_viscosity,
            perturbation_amplitude=perturbation_amplitude,
            perturbation_mode=case_mode,
            dt=dt,
            t_end=t_end,
            save_every=save_every,
            fit_window=fit_window,
            duration_label="fast_validation",
            min_saved_samples=min_saved_samples,
            min_early_growth_rate=min_early_growth_rate,
            min_early_growth_factor=min_early_growth_factor,
            min_max_growth_factor=min_max_growth_factor,
            min_reconnected_flux_amplification=min_reconnected_flux_amplification,
            min_island_width_amplification=min_island_width_amplification,
            max_relative_energy_increase=max_relative_energy_increase,
        )
        cases.append(
            _double_harris_parameter_sweep_case(
                label,
                mode=case_mode,
                width=case_width,
                resistivity=case_resistivity,
                viscosity=case_viscosity,
                dt=dt,
                t_end=t_end,
                save_every=save_every,
                result=result,
            )
        )

    case_index = np.arange(len(cases), dtype=np.int64)
    case_label = np.asarray([case["case_label"] for case in cases])
    mode_x = np.asarray([case["mode_x"] for case in cases], dtype=np.int64)
    mode_y = np.asarray([case["mode_y"] for case in cases], dtype=np.int64)
    width_values = np.asarray([case["width"] for case in cases], dtype=np.float64)
    resistivity_values = np.asarray(
        [case["resistivity"] for case in cases],
        dtype=np.float64,
    )
    viscosity_array = np.asarray([case["viscosity"] for case in cases], dtype=np.float64)
    dt_values = np.asarray([case["dt"] for case in cases], dtype=np.float64)
    t_end_values = np.asarray([case["t_end"] for case in cases], dtype=np.float64)
    save_every_values = np.asarray([case["save_every"] for case in cases], dtype=np.int64)
    samples = np.asarray([case["samples"] for case in cases], dtype=np.int64)
    passed = np.asarray([case["passed"] for case in cases], dtype=bool)
    growth_rate = np.asarray(
        [case["fitted_early_growth_rate"] for case in cases],
        dtype=np.float64,
    )
    early_growth = np.asarray(
        [case["early_growth_factor"] for case in cases],
        dtype=np.float64,
    )
    max_growth = np.asarray([case["max_growth_factor"] for case in cases], dtype=np.float64)
    flux_amplification = np.asarray(
        [case["reconnected_flux_amplification"] for case in cases],
        dtype=np.float64,
    )
    seed_flux_amplification = np.asarray(
        [case["seed_mode_reconnected_flux_amplification"] for case in cases],
        dtype=np.float64,
    )
    island_width_amplification = np.asarray(
        [case["island_width_amplification"] for case in cases],
        dtype=np.float64,
    )
    energy_increase = np.asarray(
        [case["relative_energy_increase"] for case in cases],
        dtype=np.float64,
    )
    max_current = np.asarray(
        [case["max_current_density_linf"] for case in cases],
        dtype=np.float64,
    )
    max_kinetic = np.asarray(
        [case["max_kinetic_energy"] for case in cases],
        dtype=np.float64,
    )
    max_x_points = np.asarray([case["max_x_point_count"] for case in cases], dtype=np.int64)
    max_o_points = np.asarray([case["max_o_point_count"] for case in cases], dtype=np.int64)
    growth_rate_spread = _relative_spread(growth_rate)
    max_growth_spread = _relative_spread(max_growth)
    checks = {
        "finite_case_metrics": bool(
            np.isfinite(growth_rate).all()
            and np.isfinite(early_growth).all()
            and np.isfinite(max_growth).all()
            and np.isfinite(flux_amplification).all()
            and np.isfinite(seed_flux_amplification).all()
            and np.isfinite(island_width_amplification).all()
            and np.isfinite(energy_increase).all()
            and np.isfinite(max_current).all()
            and np.isfinite(max_kinetic).all()
        ),
        "case_count_at_least_three": len(cases) >= 3,
        "all_subcases_passed": bool(np.all(passed)),
        "early_growth_positive_all": bool(np.all(growth_rate >= min_early_growth_rate)),
        "visible_growth_all": bool(np.all(max_growth >= min_max_growth_factor)),
        "reconnected_flux_amplifies_all": bool(
            np.all(flux_amplification >= min_reconnected_flux_amplification)
        ),
        "island_width_amplifies_all": bool(
            np.all(island_width_amplification >= min_island_width_amplification)
        ),
        "energy_dissipative_all": bool(
            np.all(energy_increase <= max_relative_energy_increase)
        ),
        "growth_rate_spread_bounded": growth_rate_spread
        <= max_relative_growth_rate_spread,
        "max_growth_spread_bounded": max_growth_spread
        <= max_relative_max_growth_spread,
    }
    diagnostics = {
        "schema": PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA,
        "equilibrium": "periodic_double_harris",
        "shape": list(shape),
        "sweep_axis": sweep_axis,
        "case_count": len(cases),
        "modes": [list(mode) for mode in modes],
        "widths": list(widths),
        "resistivities": list(resistivities),
        "viscosity_values": (
            list(viscosity_values) if viscosity_values is not None else None
        ),
        "width": width,
        "amplitude": amplitude,
        "resistivity": resistivity,
        "viscosity": viscosity,
        "perturbation_amplitude": perturbation_amplitude,
        "perturbation_mode": list(perturbation_mode),
        "dt": dt,
        "t_end": t_end,
        "save_interval": save_interval,
        "save_every": save_every,
        "fit_window": list(fit_window),
        "growth_rate_spread": growth_rate_spread,
        "max_growth_spread": max_growth_spread,
        "min_growth_rate": float(np.min(growth_rate)),
        "min_max_growth_factor_observed": float(np.min(max_growth)),
        "max_relative_energy_increase_observed": float(np.max(energy_increase)),
        "cases": cases,
        "references": {
            "scope": (
                "Deterministic seeded double-Harris parameter sweep for nonlinear "
                "response diagnostics. This is a validation-only anomaly gate, "
                "not a production FKR, Rutherford, Sweet-Parker, or plasmoid claim."
            ),
            "literature": (
                "Anchored to Harris current-sheet validation practice: seed-mode, "
                "sheet-width, and resistivity sweeps are required before promoting "
                "single-run media to physics claims."
            ),
        },
    }
    validation = {
        "schema": "mhx.validation.periodic_double_harris_parameter_sweep.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "min_saved_samples": min_saved_samples,
            "min_early_growth_rate": min_early_growth_rate,
            "min_early_growth_factor": min_early_growth_factor,
            "min_max_growth_factor": min_max_growth_factor,
            "min_reconnected_flux_amplification": min_reconnected_flux_amplification,
            "min_island_width_amplification": min_island_width_amplification,
            "max_relative_energy_increase": max_relative_energy_increase,
            "max_relative_growth_rate_spread": max_relative_growth_rate_spread,
            "max_relative_max_growth_spread": max_relative_max_growth_spread,
        },
        "diagnostics": diagnostics,
    }
    return PeriodicDoubleHarrisParameterSweepResult(
        sweep_axis=sweep_axis,
        case_index=case_index,
        case_label=case_label,
        mode_x=mode_x,
        mode_y=mode_y,
        width=width_values,
        resistivity=resistivity_values,
        viscosity=viscosity_array,
        dt=dt_values,
        t_end=t_end_values,
        save_every=save_every_values,
        samples=samples,
        passed=passed,
        fitted_early_growth_rate=growth_rate,
        early_growth_factor=early_growth,
        max_growth_factor=max_growth,
        reconnected_flux_amplification=flux_amplification,
        seed_mode_reconnected_flux_amplification=seed_flux_amplification,
        island_width_amplification=island_width_amplification,
        relative_energy_increase=energy_increase,
        max_current_density_linf=max_current,
        max_kinetic_energy=max_kinetic,
        max_x_point_count=max_x_points,
        max_o_point_count=max_o_points,
        growth_rate_spread=growth_rate_spread,
        max_growth_spread=max_growth_spread,
        diagnostics=diagnostics,
        validation=validation,
    )


def assess_periodic_double_harris_promotion(
    run_dir: str | Path,
    *,
    convergence_dirs: tuple[str | Path, ...] = (),
    require_movies: bool = True,
    min_history_samples: int = 30,
    min_convergence_dirs: int = 1,
    min_t_end: float = DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
    min_reconnected_flux_amplification: float = 1.05,
    min_island_width_amplification: float = 1.05,
    max_relative_energy_increase: float = 1.0e-8,
) -> PeriodicDoubleHarrisPromotionAssessment:
    """Assess whether a seeded double-Harris bundle can be promoted in docs.

    Passing this gate promotes a run to convergence-backed validation evidence,
    not to a production Rutherford/plasmoid claim. Production claims still need
    larger aspect-ratio, Lundquist-number, seed, and duration campaigns.
    """
    root = Path(run_dir)
    if min_history_samples < 1:
        raise ValueError("min_history_samples must be >= 1")
    if min_convergence_dirs < 0:
        raise ValueError("min_convergence_dirs must be non-negative")
    if min_t_end <= 0.0:
        raise ValueError("min_t_end must be positive")
    if min_reconnected_flux_amplification < 0.0:
        raise ValueError("min_reconnected_flux_amplification must be non-negative")
    if min_island_width_amplification < 0.0:
        raise ValueError("min_island_width_amplification must be non-negative")
    if max_relative_energy_increase < 0.0:
        raise ValueError("max_relative_energy_increase must be non-negative")

    diagnostics_json = _read_json_if_exists(root / "diagnostics.json")
    run_validation = _read_json_if_exists(root / "validation.json")
    run_manifest = _read_json_if_exists(root / "manifest.json")
    history_path = root / "periodic_double_harris_seeded_long_run.npz"
    history, history_schema = _load_npz_for_promotion(history_path)
    required_history_keys = (
        "time",
        "perturbation_norm",
        "reconnected_flux",
        "seed_mode_reconnected_flux",
        "rutherford_island_width",
        "dominant_flux_mode_x",
        "dominant_flux_mode_y",
        "magnetic_energy",
        "kinetic_energy",
        "total_energy",
        "current_density_linf",
        "x_point_count",
        "o_point_count",
    )
    history_keys_present = bool(history) and all(key in history for key in required_history_keys)
    finite_histories = history_keys_present and all(
        np.isfinite(np.asarray(history[key], dtype=np.float64)).all()
        for key in required_history_keys
        if key
        not in {
            "dominant_flux_mode_x",
            "dominant_flux_mode_y",
            "x_point_count",
            "o_point_count",
        }
    )
    time_values = (
        np.asarray(history.get("time", []), dtype=np.float64)
        if history
        else np.asarray([], dtype=np.float64)
    )
    history_sample_count = int(time_values.size)
    terminal_time = float(time_values[-1]) if time_values.size else float("nan")
    relative_energy_increase = (
        _relative_energy_increase(np.asarray(history["total_energy"], dtype=np.float64))
        if history and "total_energy" in history
        else float("inf")
    )
    reconnected_flux_amplification = _history_amplification(
        history.get("reconnected_flux") if history else None
    )
    island_width_amplification = _history_amplification(
        history.get("rutherford_island_width") if history else None
    )
    max_x_point_count = (
        int(np.max(np.asarray(history["x_point_count"], dtype=np.int64)))
        if history and "x_point_count" in history
        else 0
    )
    max_o_point_count = (
        int(np.max(np.asarray(history["o_point_count"], dtype=np.int64)))
        if history and "o_point_count" in history
        else 0
    )
    movie_paths = (
        root / "figures" / "periodic_double_harris_flux.gif",
        root / "figures" / "periodic_double_harris_current.gif",
    )
    convergence_reports = tuple(
        _double_harris_evidence_dir_status(Path(path)) for path in convergence_dirs
    )
    checks = {
        "execution_diagnostics_present": diagnostics_json is not None,
        "execution_validation_present": run_validation is not None,
        "run_manifest_present": run_manifest is not None,
        "execution_validation_passed": bool(run_validation and run_validation.get("passed")),
        "history_schema_supported": history_schema
        == PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA,
        "required_history_keys_present": history_keys_present,
        "finite_history_arrays": finite_histories,
        "minimum_history_samples": history_sample_count >= min_history_samples,
        "minimum_duration_reached": bool(np.isfinite(terminal_time) and terminal_time >= min_t_end),
        "energy_increase_within_tolerance": relative_energy_increase
        <= max_relative_energy_increase,
        "reconnected_flux_amplifies": reconnected_flux_amplification
        >= min_reconnected_flux_amplification,
        "island_width_amplifies": island_width_amplification
        >= min_island_width_amplification,
        "critical_point_counts_present": bool(
            history and "x_point_count" in history and "o_point_count" in history
        ),
        "x_critical_points_detected": max_x_point_count > 0,
        "o_critical_points_detected": max_o_point_count > 0,
        "fixed_scale_movies_present": (not require_movies)
        or all(path.exists() and path.stat().st_size > 0 for path in movie_paths),
        "convergence_bundle_count": len(convergence_reports) >= min_convergence_dirs,
        "convergence_bundles_passed": len(convergence_reports) >= min_convergence_dirs
        and all(report["passed"] for report in convergence_reports),
    }
    thresholds = {
        "min_history_samples": int(min_history_samples),
        "min_convergence_dirs": int(min_convergence_dirs),
        "min_t_end": float(min_t_end),
        "min_reconnected_flux_amplification": float(min_reconnected_flux_amplification),
        "min_island_width_amplification": float(min_island_width_amplification),
        "max_relative_energy_increase": float(max_relative_energy_increase),
        "require_movies": bool(require_movies),
    }
    diagnostics = {
        "schema": PERIODIC_DOUBLE_HARRIS_PROMOTION_SCHEMA,
        "run_dir": str(root),
        "claim_level_if_passed": "validation",
        "claim_boundary": (
            "Promotion evidence for seeded periodic double-Harris validation. "
            "Passing promotes the bundle to convergence-backed validation media; "
            "it does not authorize production Rutherford, Sweet-Parker, or "
            "plasmoid-chain claims."
        ),
        "history_schema": history_schema,
        "history_sample_count": history_sample_count,
        "terminal_time": terminal_time,
        "relative_energy_increase": relative_energy_increase,
        "reconnected_flux_amplification": reconnected_flux_amplification,
        "island_width_amplification": island_width_amplification,
        "max_x_point_count": max_x_point_count,
        "max_o_point_count": max_o_point_count,
        "convergence_dirs": [str(Path(path)) for path in convergence_dirs],
        "convergence_reports": list(convergence_reports),
        "thresholds": thresholds,
    }
    validation = {
        "schema": "mhx.validation.periodic_double_harris_promotion.gates.v1",
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": thresholds,
        "diagnostics": diagnostics,
    }
    return PeriodicDoubleHarrisPromotionAssessment(
        run_dir=root,
        promotion_ready=bool(validation["passed"]),
        diagnostics=diagnostics,
        validation=validation,
    )


def write_periodic_double_harris_promotion_report(
    run_dir: str | Path,
    *,
    outdir: str | Path | None = None,
    convergence_dirs: tuple[str | Path, ...] = (),
    require_movies: bool = True,
    min_history_samples: int = 30,
    min_convergence_dirs: int = 1,
    min_t_end: float = DOUBLE_HARRIS_README_MEDIA_MIN_T_END,
    min_reconnected_flux_amplification: float = 1.05,
    min_island_width_amplification: float = 1.05,
    max_relative_energy_increase: float = 1.0e-8,
) -> tuple[Path, dict[str, Any]]:
    """Write a promotion-boundary report for seeded double-Harris validation."""
    assessment = assess_periodic_double_harris_promotion(
        run_dir,
        convergence_dirs=convergence_dirs,
        require_movies=require_movies,
        min_history_samples=min_history_samples,
        min_convergence_dirs=min_convergence_dirs,
        min_t_end=min_t_end,
        min_reconnected_flux_amplification=min_reconnected_flux_amplification,
        min_island_width_amplification=min_island_width_amplification,
        max_relative_energy_increase=max_relative_energy_increase,
    )
    report_dir = Path(outdir) if outdir is not None else assessment.run_dir / "promotion"
    figures_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    readiness_path = report_dir / "promotion_readiness.json"
    validation_path = report_dir / "validation.json"
    matrix_path = _write_double_harris_promotion_matrix(
        figures_dir,
        validation=assessment.validation,
    )
    readiness = {
        **assessment.diagnostics,
        "promotion_ready": assessment.promotion_ready,
        "validation_schema": assessment.validation["schema"],
        "checks": assessment.validation["checks"],
    }
    readiness_path.write_text(json.dumps(readiness, indent=2, sort_keys=True), encoding="utf-8")
    validation_path.write_text(
        json.dumps(assessment.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    manifest_path = report_dir / "manifest.json"
    write_manifest(
        manifest_path,
        config=readiness,
        outputs={
            "promotion_readiness": readiness_path.name,
            "validation": validation_path.name,
            "promotion_matrix": matrix_path.relative_to(report_dir).as_posix(),
            "artifact_manifest": "artifact_manifest.json",
        },
        claim_level="validation",
        claim_scope=assessment.diagnostics["claim_boundary"],
    )
    write_artifact_manifest(report_dir)
    return manifest_path, assessment.validation


def write_periodic_current_sheet_eigenvalue_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write periodic-current-sheet eigenvalue JSON, NPZ, figure, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_current_sheet_eigenvalue_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_current_sheet_eigenvalue.npz"
    manifest_path = output_dir / "manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA,
        matrix=result.matrix,
        eigenvalues_real=result.eigenvalues.real,
        eigenvalues_imag=result.eigenvalues.imag,
        selected_eigenvalue_real=result.selected_eigenvalue.real,
        selected_eigenvalue_imag=result.selected_eigenvalue.imag,
        selected_eigenvector_real=result.selected_eigenvector.real,
        selected_eigenvector_imag=result.selected_eigenvector.imag,
        selected_residual_norm=result.selected_residual_norm,
        max_real_part=result.max_real_part,
        max_non_gauge_real_part=result.max_non_gauge_real_part,
    )

    figure_path = plot_periodic_current_sheet_spectrum(
        result.eigenvalues,
        selected_eigenvalue=result.selected_eigenvalue,
        max_allowed_real_part=float(
            result.validation["thresholds"]["max_allowed_non_gauge_real_part"]
        ),
        residual_norm=result.selected_residual_norm,
        max_residual_norm=float(result.validation["thresholds"]["max_selected_residual_norm"]),
        path=output_dir / "figures" / "periodic_current_sheet_spectrum.png",
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "periodic_current_sheet_spectrum": str(figure_path.relative_to(output_dir)),
        },
        claim_level="validation",
        claim_scope="Periodic current-sheet spectrum validation.",
    )
    return manifest_path, result.validation


def write_periodic_current_sheet_nonlinear_bridge_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write nonlinear current-sheet differentiability JSON, NPZ, figure, manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_current_sheet_nonlinear_bridge_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_current_sheet_nonlinear_bridge.npz"
    manifest_path = output_dir / "manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA,
        epsilon=result.epsilons,
        relative_error=result.relative_errors,
        convergence_order=result.convergence_order,
        tangent_norm=result.tangent_norm,
        finest_relative_error=result.finest_relative_error,
        perturbation_psi=np.asarray(result.perturbation.psi),
        perturbation_omega=np.asarray(result.perturbation.omega),
        tangent_final_psi=np.asarray(result.tangent_final.psi),
        tangent_final_omega=np.asarray(result.tangent_final.omega),
    )

    figure_path = plot_nonlinear_current_sheet_bridge(
        result.epsilons,
        result.relative_errors,
        convergence_order=result.convergence_order,
        min_convergence_order=float(result.validation["thresholds"]["min_convergence_order"]),
        max_finest_relative_error=float(
            result.validation["thresholds"]["max_finest_relative_error"]
        ),
        path=output_dir / "figures" / "periodic_current_sheet_nonlinear_bridge.png",
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "periodic_current_sheet_nonlinear_bridge": str(
                figure_path.relative_to(output_dir)
            ),
        },
        claim_level="validation",
        claim_scope="Nonlinear current-sheet differentiability bridge validation.",
    )
    return manifest_path, result.validation


def write_periodic_current_sheet_timedomain_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write periodic-current-sheet time-domain JSON, NPZ, figure, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_current_sheet_timedomain_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_current_sheet_timedomain.npz"
    manifest_path = output_dir / "manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA,
        time=result.times,
        amplitude=result.amplitudes,
        exact_amplitude=result.exact_amplitudes,
        relative_state_error=result.relative_state_error,
        selected_eigenvalue=result.selected_eigenvalue,
        fitted_decay_rate=result.fitted_decay_rate,
        relative_decay_rate_error=result.relative_decay_rate_error,
        selected_residual_norm=result.selected_residual_norm,
        initial_psi=np.asarray(result.initial_state.psi),
        initial_omega=np.asarray(result.initial_state.omega),
        final_psi=np.asarray(result.final_state.psi),
        final_omega=np.asarray(result.final_state.omega),
    )

    figure_path = plot_periodic_current_sheet_timedomain(
        result.times,
        result.amplitudes,
        result.exact_amplitudes,
        result.relative_state_error,
        selected_eigenvalue=result.selected_eigenvalue,
        fitted_decay_rate=result.fitted_decay_rate,
        max_relative_state_error=float(
            result.validation["thresholds"]["max_relative_state_error"]
        ),
        path=output_dir / "figures" / "periodic_current_sheet_timedomain.png",
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "periodic_current_sheet_timedomain": str(figure_path.relative_to(output_dir)),
        },
        claim_level="validation",
        claim_scope="Periodic current-sheet time-domain operator replay validation.",
    )
    return manifest_path, result.validation


def write_periodic_double_harris_nonlinear_growth_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write double-Harris nonlinear-growth JSON, NPZ, figure, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_double_harris_nonlinear_growth_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_double_harris_nonlinear_growth.npz"
    manifest_path = output_dir / "manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA,
        eigenvalues_real=result.eigenvalues.real,
        eigenvalues_imag=result.eigenvalues.imag,
        selected_eigenvalue_real=result.selected_eigenvalue.real,
        selected_eigenvalue_imag=result.selected_eigenvalue.imag,
        selected_eigenvector=result.selected_eigenvector,
        selected_residual_norm=result.selected_residual_norm,
        time=result.time,
        perturbation_norm=result.perturbation_norm,
        expected_perturbation_norm=result.expected_perturbation_norm,
        fitted_growth_rate=result.fitted_growth_rate,
        relative_growth_error=result.relative_growth_error,
        growth_factor=result.growth_factor,
        base_initial_psi=np.asarray(result.base_initial_state.psi),
        base_final_psi=np.asarray(result.base_final_state.psi),
        perturbed_final_psi=np.asarray(result.perturbed_final_state.psi),
        base_final_omega=np.asarray(result.base_final_state.omega),
        perturbed_final_omega=np.asarray(result.perturbed_final_state.omega),
    )
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=tuple(result.diagnostics["shape"])))
    x, y = grid.axes()
    figure_path = plot_double_harris_nonlinear_growth(
        result.time,
        result.perturbation_norm,
        result.expected_perturbation_norm,
        selected_eigenvalue=result.selected_eigenvalue.real,
        fitted_growth_rate=result.fitted_growth_rate,
        relative_growth_error=result.relative_growth_error,
        base_initial_psi=result.base_initial_state.psi,
        base_final_psi=result.base_final_state.psi,
        perturbed_final_psi=result.perturbed_final_state.psi,
        x=x,
        y=y,
        path=output_dir / "figures" / "periodic_double_harris_nonlinear_growth.png",
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "periodic_double_harris_nonlinear_growth": str(
                figure_path.relative_to(output_dir)
            ),
        },
        claim_level="validation",
        claim_scope=(
            "Growth-rate validation for an unstable periodic double-Harris "
            "current sheet; not a production plasmoid/Rutherford claim."
        ),
    )
    return manifest_path, result.validation


def write_periodic_double_harris_seeded_long_run_validation(
    outdir: str | Path,
    *,
    movies: bool = False,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write seeded double-Harris long-run JSON, NPZ, figures, GIFs, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_double_harris_seeded_long_run_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_double_harris_seeded_long_run.npz"
    manifest_path = output_dir / "manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA,
        time=result.time,
        perturbation_norm=result.perturbation_norm,
        reconnected_flux=result.reconnected_flux,
        seed_mode_reconnected_flux=result.seed_mode_reconnected_flux,
        rutherford_island_width=result.rutherford_island_width,
        dominant_flux_mode_x=result.dominant_flux_mode_x,
        dominant_flux_mode_y=result.dominant_flux_mode_y,
        magnetic_energy=result.magnetic_energy,
        kinetic_energy=result.kinetic_energy,
        total_energy=result.total_energy,
        current_density_linf=result.current_density_linf,
        x_point_count=result.x_point_count,
        o_point_count=result.o_point_count,
        fitted_early_growth_rate=result.fitted_early_growth_rate,
        early_growth_factor=result.early_growth_factor,
        max_growth_factor=result.max_growth_factor,
        reconnected_flux_amplification=result.reconnected_flux_amplification,
        island_width_amplification=result.island_width_amplification,
        base_time=np.asarray(result.base_trajectory.times),
        perturbed_time=np.asarray(result.perturbed_trajectory.times),
        base_psi=np.asarray(result.base_trajectory.states.psi),
        base_omega=np.asarray(result.base_trajectory.states.omega),
        perturbed_psi=np.asarray(result.perturbed_trajectory.states.psi),
        perturbed_omega=np.asarray(result.perturbed_trajectory.states.omega),
        base_initial_psi=np.asarray(result.base_initial_state.psi),
        base_initial_omega=np.asarray(result.base_initial_state.omega),
        perturbed_initial_psi=np.asarray(result.perturbed_initial_state.psi),
        perturbed_initial_omega=np.asarray(result.perturbed_initial_state.omega),
    )
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=tuple(result.diagnostics["shape"])))
    figure_path = plot_double_harris_seeded_long_run(
        result.time,
        result.perturbation_norm,
        result.magnetic_energy,
        result.kinetic_energy,
        result.total_energy,
        result.current_density_linf,
        result.perturbed_initial_state.psi,
        result.perturbed_trajectory.states.psi[-1],
        result.base_trajectory.states.psi[-1],
        fitted_early_growth_rate=result.fitted_early_growth_rate,
        fit_window=tuple(result.diagnostics["fit_window"]),
        reconnected_flux=result.reconnected_flux,
        rutherford_island_width=result.rutherford_island_width,
        path=output_dir / "figures" / "periodic_double_harris_seeded_long_run.png",
    )
    outputs: dict[str, str] = {
        "diagnostics": diagnostics_path.name,
        "validation": validation_path.name,
        "history": history_path.name,
        "periodic_double_harris_seeded_long_run": str(
            figure_path.relative_to(output_dir)
        ),
    }
    if movies:
        extent = (0.0, grid.lengths[0], 0.0, grid.lengths[1])
        flux_path = plot_flux_gif(
            result.perturbed_trajectory,
            path=output_dir / "figures" / "periodic_double_harris_flux.gif",
            extent=extent,
        )
        current_path = plot_current_density_gif(
            result.perturbed_trajectory,
            path=output_dir / "figures" / "periodic_double_harris_current.gif",
            extent=extent,
            lengths=grid.lengths,
        )
        outputs["periodic_double_harris_flux_movie"] = str(
            flux_path.relative_to(output_dir)
        )
        outputs["periodic_double_harris_current_movie"] = str(
            current_path.relative_to(output_dir)
        )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs=outputs,
        claim_level="validation",
        claim_scope=(
            "Seeded longer nonlinear periodic double-Harris replay with finite, "
            "dissipative histories; not yet a converged plasmoid/Rutherford claim."
        ),
    )
    return manifest_path, result.validation


def write_periodic_double_harris_convergence_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write seeded double-Harris convergence JSON, NPZ, figure, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_double_harris_convergence_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_double_harris_convergence.npz"
    manifest_path = output_dir / "manifest.json"
    artifact_manifest_path = output_dir / "artifact_manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA,
        case_kind=result.case_kind,
        resolution=result.resolution,
        dt=result.dt,
        samples=result.samples,
        fitted_early_growth_rate=result.fitted_early_growth_rate,
        early_growth_factor=result.early_growth_factor,
        max_growth_factor=result.max_growth_factor,
        reconnected_flux_amplification=result.reconnected_flux_amplification,
        island_width_amplification=result.island_width_amplification,
        relative_energy_increase=result.relative_energy_increase,
        max_current_density_linf=result.max_current_density_linf,
        max_kinetic_energy=result.max_kinetic_energy,
    )
    figure_path = plot_double_harris_convergence(
        result.case_kind,
        result.resolution,
        result.dt,
        result.fitted_early_growth_rate,
        result.max_growth_factor,
        result.relative_energy_increase,
        result.max_current_density_linf,
        max_relative_growth_rate_spread=float(
            result.validation["thresholds"]["max_relative_growth_rate_spread"]
        ),
        max_relative_max_growth_spread=float(
            result.validation["thresholds"]["max_relative_max_growth_spread"]
        ),
        path=output_dir / "figures" / "periodic_double_harris_convergence.png",
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "artifact_manifest": artifact_manifest_path.name,
            "periodic_double_harris_convergence": str(
                figure_path.relative_to(output_dir)
            ),
        },
        claim_level="validation",
        claim_scope=(
            "Tiny deterministic resolution/time-step sweep for seeded periodic "
            "double-Harris replay; production claims require larger convergence "
            "and seed/aspect-ratio campaigns."
        ),
    )
    write_artifact_manifest(output_dir, path=artifact_manifest_path)
    return manifest_path, result.validation


def write_periodic_double_harris_parameter_sweep_validation(
    outdir: str | Path,
    **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write seeded double-Harris parameter-sweep JSON, NPZ, figure, and manifest."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_periodic_double_harris_parameter_sweep_validation(**kwargs)

    diagnostics_path = output_dir / "diagnostics.json"
    validation_path = output_dir / "validation.json"
    history_path = output_dir / "periodic_double_harris_parameter_sweep.npz"
    manifest_path = output_dir / "manifest.json"
    artifact_manifest_path = output_dir / "artifact_manifest.json"
    diagnostics_path.write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(result.validation, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    np.savez_compressed(
        history_path,
        schema=PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA,
        sweep_axis=result.sweep_axis,
        case_index=result.case_index,
        case_label=result.case_label,
        mode_x=result.mode_x,
        mode_y=result.mode_y,
        width=result.width,
        resistivity=result.resistivity,
        viscosity=result.viscosity,
        dt=result.dt,
        t_end=result.t_end,
        save_every=result.save_every,
        samples=result.samples,
        passed=result.passed,
        fitted_early_growth_rate=result.fitted_early_growth_rate,
        early_growth_factor=result.early_growth_factor,
        max_growth_factor=result.max_growth_factor,
        reconnected_flux_amplification=result.reconnected_flux_amplification,
        seed_mode_reconnected_flux_amplification=(
            result.seed_mode_reconnected_flux_amplification
        ),
        island_width_amplification=result.island_width_amplification,
        relative_energy_increase=result.relative_energy_increase,
        max_current_density_linf=result.max_current_density_linf,
        max_kinetic_energy=result.max_kinetic_energy,
        max_x_point_count=result.max_x_point_count,
        max_o_point_count=result.max_o_point_count,
        growth_rate_spread=result.growth_rate_spread,
        max_growth_spread=result.max_growth_spread,
    )
    figure_path = _write_double_harris_parameter_sweep_figure(
        output_dir / "figures" / "periodic_double_harris_parameter_sweep.png",
        result,
    )
    write_manifest(
        manifest_path,
        config=result.diagnostics,
        outputs={
            "diagnostics": diagnostics_path.name,
            "validation": validation_path.name,
            "history": history_path.name,
            "artifact_manifest": artifact_manifest_path.name,
            "periodic_double_harris_parameter_sweep": str(
                figure_path.relative_to(output_dir)
            ),
        },
        claim_level="validation",
        claim_scope=(
            "Seeded periodic double-Harris parameter sweep with finite, dissipative "
            "response diagnostics; not a production FKR/Rutherford/plasmoid claim."
        ),
    )
    write_artifact_manifest(output_dir, path=artifact_manifest_path)
    return manifest_path, result.validation


def _dense_matrix(operator) -> np.ndarray:
    vector_size = int(operator.shape[0])
    columns = jax.lax.map(operator, jnp.eye(vector_size), batch_size=128)
    return np.asarray(columns, dtype=np.float64).T


def _fine_mode_overlap(mode: np.ndarray, fine_modes: np.ndarray, shape: tuple[int, int]) -> float:
    """Return the part of ``mode`` that modes on a grid with twice the ``nx`` reproduce.

    The leading rate is degenerate, because the mode can shift along the sheet, so
    all fine modes of that rate are used. Pairs of fine cells average to one cell.
    """
    coarse = fine_modes.reshape(2, shape[0], 2, shape[1], -1).mean(axis=2)
    coarse = coarse.reshape(mode.size, -1)
    coarse = np.concatenate((coarse.real, coarse.imag), axis=1)
    coefficients = np.linalg.lstsq(coarse, mode.ravel(), rcond=1.0e-8)[0]
    return float(np.linalg.norm(coarse @ coefficients) / np.linalg.norm(mode))


def _gauge_residuals(operator, shape: tuple[int, int]) -> dict[str, float]:
    ones = jnp.ones(shape)
    zeros = jnp.zeros(shape)
    vectors = {
        "constant_flux": flatten_reduced_mhd_state(ReducedMHDState(psi=ones, omega=zeros)),
        "constant_vorticity": flatten_reduced_mhd_state(
            ReducedMHDState(psi=zeros, omega=ones)
        ),
    }
    return {
        name: _dense_eigen_residual(
            None,
            np.asarray(vector),
            0.0,
            action=np.asarray(operator(vector)),
        )
        for name, vector in vectors.items()
    }


def _dense_eigen_residual(
    matrix: np.ndarray | None,
    vector: np.ndarray,
    eigenvalue: complex | float,
    *,
    action: np.ndarray | None = None,
) -> float:
    vector_array = np.asarray(vector)
    operator_action = action if action is not None else np.asarray(matrix @ vector_array)
    residual = operator_action - eigenvalue * vector_array
    return float(np.linalg.norm(residual.ravel()) / np.linalg.norm(vector_array.ravel()))


def _select_real_decaying_eigenpair(
    eigenvalues: np.ndarray,
    *,
    imag_tolerance: float,
    min_decay_rate: float,
) -> int:
    mask = (np.abs(eigenvalues.imag) <= imag_tolerance) & (
        eigenvalues.real <= -min_decay_rate
    )
    if not np.any(mask):
        raise RuntimeError(
            "periodic current-sheet spectrum has no real decaying eigenpair "
            f"with |Im(lambda)| <= {imag_tolerance} and Re(lambda) <= {-min_decay_rate}"
        )
    candidates = np.flatnonzero(mask)
    return int(candidates[np.argmax(eigenvalues[mask].real)])


def _select_unstable_eigenpair(
    eigenvalues: np.ndarray,
    *,
    gauge_eigenvalue_radius: float,
    min_growth_rate: float,
) -> int:
    mask = (np.abs(eigenvalues) > gauge_eigenvalue_radius) & (
        eigenvalues.real >= min_growth_rate
    )
    if not np.any(mask):
        raise RuntimeError(
            "periodic double-Harris spectrum has no unstable non-gauge mode "
            f"with Re(lambda) >= {min_growth_rate}"
        )
    candidates = np.flatnonzero(mask)
    return int(candidates[np.argmax(eigenvalues[mask].real)])


def _rk4_linear_replay(
    matrix: np.ndarray,
    vector0: np.ndarray,
    *,
    dt: float,
    steps: int,
    save_every: int,
) -> tuple[np.ndarray, np.ndarray]:
    state = np.asarray(vector0, dtype=np.float64).copy()
    saved_times: list[float] = []
    saved_states: list[np.ndarray] = []
    for step_index in range(steps):
        k1 = matrix @ state
        k2 = matrix @ (state + 0.5 * dt * k1)
        k3 = matrix @ (state + 0.5 * dt * k2)
        k4 = matrix @ (state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if (step_index + 1) % save_every == 0:
            saved_times.append((step_index + 1) * dt)
            saved_states.append(state.copy())
    return np.asarray(saved_times), np.vstack(saved_states)


def _trajectory_difference_norms(
    base_initial: ReducedMHDState,
    saved_times,
    base_states: ReducedMHDState,
    perturbed_initial: ReducedMHDState,
    perturbed_states: ReducedMHDState,
    *,
    perturbation_amplitude: float,
) -> tuple[np.ndarray, np.ndarray]:
    states_base = (base_initial,) + tuple(
        ReducedMHDState(psi=base_states.psi[index], omega=base_states.omega[index])
        for index in range(base_states.psi.shape[0])
    )
    states_perturbed = (perturbed_initial,) + tuple(
        ReducedMHDState(
            psi=perturbed_states.psi[index],
            omega=perturbed_states.omega[index],
        )
        for index in range(perturbed_states.psi.shape[0])
    )
    times = np.concatenate(
        (
            np.asarray([0.0], dtype=np.float64),
            np.asarray(saved_times, dtype=np.float64),
        )
    )
    amplitudes = []
    for base_state, perturbed_state in zip(states_base, states_perturbed, strict=True):
        difference = ReducedMHDState(
            psi=perturbed_state.psi - base_state.psi,
            omega=perturbed_state.omega - base_state.omega,
        )
        amplitudes.append(
            _array_norm(flatten_reduced_mhd_state(difference)) / perturbation_amplitude
        )
    return times, np.asarray(amplitudes, dtype=np.float64)


def _trajectory_energy_and_current_histories(
    initial_state: ReducedMHDState,
    saved_states: ReducedMHDState,
    *,
    lengths: tuple[float, float],
) -> dict[str, np.ndarray]:
    states = (initial_state,) + tuple(
        ReducedMHDState(psi=saved_states.psi[index], omega=saved_states.omega[index])
        for index in range(saved_states.psi.shape[0])
    )
    magnetic = []
    kinetic = []
    current_linf = []
    for state in states:
        magnetic.append(float(magnetic_energy(state, lengths=lengths)))
        kinetic.append(float(kinetic_energy(state, lengths=lengths)))
        current_linf.append(
            float(jnp.max(jnp.abs(current_density(state.psi, lengths=lengths))))
        )
    magnetic_array = np.asarray(magnetic, dtype=np.float64)
    kinetic_array = np.asarray(kinetic, dtype=np.float64)
    return {
        "magnetic": magnetic_array,
        "kinetic": kinetic_array,
        "total": magnetic_array + kinetic_array,
        "current_density_linf": np.asarray(current_linf, dtype=np.float64),
    }


def _trajectory_reconnection_histories(
    base_initial_state: ReducedMHDState,
    base_saved_states: ReducedMHDState,
    perturbed_initial_state: ReducedMHDState,
    perturbed_saved_states: ReducedMHDState,
    *,
    lengths: tuple[float, float],
    mode: tuple[int, int],
    magnetic_shear: float,
) -> dict[str, np.ndarray]:
    base_states = (base_initial_state,) + tuple(
        ReducedMHDState(
            psi=base_saved_states.psi[index],
            omega=base_saved_states.omega[index],
        )
        for index in range(base_saved_states.psi.shape[0])
    )
    perturbed_states = (perturbed_initial_state,) + tuple(
        ReducedMHDState(
            psi=perturbed_saved_states.psi[index],
            omega=perturbed_saved_states.omega[index],
        )
        for index in range(perturbed_saved_states.psi.shape[0])
    )
    reconnected_flux = []
    seed_mode_reconnected_flux = []
    island_width = []
    dominant_flux_mode_x = []
    dominant_flux_mode_y = []
    x_point_count = []
    o_point_count = []
    for base_state, perturbed_state in zip(base_states, perturbed_states, strict=True):
        delta_state = ReducedMHDState(
            psi=perturbed_state.psi - base_state.psi,
            omega=perturbed_state.omega - base_state.omega,
        )
        flux_value, dominant_mode = _dominant_low_mode_flux_amplitude(delta_state.psi)
        seed_flux_value = float(reconnected_flux_amplitude(delta_state, mode=mode))
        reconnected_flux.append(flux_value)
        seed_mode_reconnected_flux.append(seed_flux_value)
        island_width.append(
            float(
                rutherford_island_full_width(
                    flux_value,
                    magnetic_shear=magnetic_shear,
                )
            )
        )
        dominant_flux_mode_x.append(dominant_mode[0])
        dominant_flux_mode_y.append(dominant_mode[1])
        points = detect_flux_critical_points(
            np.asarray(perturbed_state.psi),
            lengths=lengths,
            max_points=32,
        )
        x_point_count.append(sum(point.kind == "X" for point in points))
        o_point_count.append(sum(point.kind == "O" for point in points))
    return {
        "reconnected_flux": np.asarray(reconnected_flux, dtype=np.float64),
        "seed_mode_reconnected_flux": np.asarray(
            seed_mode_reconnected_flux,
            dtype=np.float64,
        ),
        "rutherford_island_width": np.asarray(island_width, dtype=np.float64),
        "dominant_flux_mode_x": np.asarray(dominant_flux_mode_x, dtype=np.int64),
        "dominant_flux_mode_y": np.asarray(dominant_flux_mode_y, dtype=np.int64),
        "x_point_count": np.asarray(x_point_count, dtype=np.int64),
        "o_point_count": np.asarray(o_point_count, dtype=np.int64),
    }


def _dominant_low_mode_flux_amplitude(psi: np.ndarray) -> tuple[float, tuple[int, int]]:
    values = np.asarray(psi, dtype=np.float64)
    coefficients = np.abs(np.fft.fftn(values) / values.size)
    mode_x = np.fft.fftfreq(values.shape[0]) * values.shape[0]
    mode_y = np.fft.fftfreq(values.shape[1]) * values.shape[1]
    cutoff_x = max(1, values.shape[0] // 4)
    cutoff_y = max(1, values.shape[1] // 4)
    low_mode_mask = (
        (np.abs(mode_x).reshape((-1, 1)) <= cutoff_x)
        & (np.abs(mode_y).reshape((1, -1)) <= cutoff_y)
    )
    low_mode_mask[0, 0] = False
    low_coefficients = np.where(low_mode_mask, coefficients, 0.0)
    flat_index = int(np.argmax(low_coefficients))
    index = np.unravel_index(flat_index, values.shape)
    mode = (int(mode_x[index[0]]), int(mode_y[index[1]]))
    state = ReducedMHDState(psi=values, omega=values)
    return float(reconnected_flux_amplitude(state, mode=mode)), mode


def _history_amplification(values: np.ndarray | None) -> float:
    if values is None:
        return 0.0
    values_array = np.asarray(values, dtype=np.float64)
    if values_array.size == 0 or not np.isfinite(values_array).all():
        return 0.0
    initial = max(float(abs(values_array[0])), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(values_array)) / initial)


def _relative_energy_increase(total_energy_values: np.ndarray) -> float:
    values = np.asarray(total_energy_values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        return float("inf")
    initial = max(float(values[0]), np.finfo(np.float64).tiny)
    return float(max(0.0, np.max(values) - values[0]) / initial)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _load_npz_for_promotion(path: Path) -> tuple[dict[str, np.ndarray], str | None]:
    if not path.exists():
        return {}, None
    with np.load(path, allow_pickle=False) as data:
        schema = str(np.asarray(data["schema"]).item()) if "schema" in data else None
        return {key: np.asarray(data[key]) for key in data.files}, schema


def _double_harris_evidence_dir_status(path: Path) -> dict[str, Any]:
    validation = _read_json_if_exists(path / "validation.json")
    manifest = _read_json_if_exists(path / "manifest.json")
    diagnostics = _read_json_if_exists(path / "diagnostics.json")
    expected_history = path / "periodic_double_harris_convergence.npz"
    validation_passed = bool(validation and validation.get("passed"))
    schema_supported = bool(
        diagnostics
        and diagnostics.get("schema") == PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA
    )
    return {
        "path": str(path),
        "exists": path.exists(),
        "validation_present": validation is not None,
        "manifest_present": manifest is not None,
        "diagnostics_schema_supported": schema_supported,
        "history_present": expected_history.exists(),
        "passed": bool(
            path.exists()
            and validation_passed
            and manifest is not None
            and schema_supported
            and expected_history.exists()
        ),
    }


def _write_double_harris_promotion_matrix(
    figure_dir: Path,
    *,
    validation: dict[str, Any],
) -> Path:
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    checks = validation.get("checks", {})
    if not isinstance(checks, dict):
        checks = {}
    labels = list(checks)
    values = np.asarray([[1.0 if bool(checks[label]) else 0.0] for label in labels])
    path = figure_dir / "promotion_matrix.png"
    fig_height = max(4.0, 0.28 * max(1, len(labels)))
    fig, axis = plt.subplots(figsize=(8.8, fig_height), constrained_layout=True)
    if labels:
        axis.imshow(values, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        axis.set_yticks(np.arange(len(labels)))
        axis.set_yticklabels([label.replace("_", " ") for label in labels])
        axis.set_xticks([0])
        axis.set_xticklabels(["pass"])
        for row, label in enumerate(labels):
            axis.text(
                0,
                row,
                "PASS" if bool(checks[label]) else "FAIL",
                ha="center",
                va="center",
                color="black",
                fontsize="small",
                fontweight="bold",
            )
    else:
        axis.text(0.5, 0.5, "no checks", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title("Periodic double-Harris promotion checks")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _double_harris_convergence_case(
    case_kind: str,
    *,
    resolution: int,
    dt: float,
    save_every: int,
    result: PeriodicDoubleHarrisSeededLongRunResult,
) -> dict[str, Any]:
    diagnostics = result.diagnostics
    return {
        "case_kind": case_kind,
        "resolution": int(resolution),
        "dt": float(dt),
        "save_every": int(save_every),
        "samples": int(diagnostics["samples"]),
        "fitted_early_growth_rate": float(result.fitted_early_growth_rate),
        "early_growth_factor": float(result.early_growth_factor),
        "max_growth_factor": float(result.max_growth_factor),
        "reconnected_flux_amplification": float(result.reconnected_flux_amplification),
        "island_width_amplification": float(result.island_width_amplification),
        "relative_energy_increase": float(diagnostics["relative_energy_increase"]),
        "max_current_density_linf": float(diagnostics["max_current_density_linf"]),
        "max_kinetic_energy": float(diagnostics["max_kinetic_energy"]),
        "passed": bool(result.validation["passed"]),
        "failed_checks": [
            name
            for name, passed in result.validation["checks"].items()
            if not bool(passed)
        ],
    }


def _double_harris_parameter_sweep_case(
    label: str,
    *,
    mode: tuple[int, int],
    width: float,
    resistivity: float,
    viscosity: float,
    dt: float,
    t_end: float,
    save_every: int,
    result: PeriodicDoubleHarrisSeededLongRunResult,
) -> dict[str, Any]:
    diagnostics = result.diagnostics
    return {
        "case_label": label,
        "mode_x": int(mode[0]),
        "mode_y": int(mode[1]),
        "width": float(width),
        "resistivity": float(resistivity),
        "viscosity": float(viscosity),
        "dt": float(dt),
        "t_end": float(t_end),
        "save_every": int(save_every),
        "samples": int(diagnostics["samples"]),
        "fitted_early_growth_rate": float(result.fitted_early_growth_rate),
        "early_growth_factor": float(result.early_growth_factor),
        "max_growth_factor": float(result.max_growth_factor),
        "reconnected_flux_amplification": float(result.reconnected_flux_amplification),
        "seed_mode_reconnected_flux_amplification": float(
            diagnostics["seed_mode_reconnected_flux_amplification"]
        ),
        "island_width_amplification": float(result.island_width_amplification),
        "relative_energy_increase": float(diagnostics["relative_energy_increase"]),
        "max_current_density_linf": float(diagnostics["max_current_density_linf"]),
        "max_kinetic_energy": float(diagnostics["max_kinetic_energy"]),
        "max_x_point_count": int(diagnostics["max_x_point_count"]),
        "max_o_point_count": int(diagnostics["max_o_point_count"]),
        "passed": bool(result.validation["passed"]),
        "failed_checks": [
            name
            for name, passed in result.validation["checks"].items()
            if not bool(passed)
        ],
    }


def _write_double_harris_parameter_sweep_figure(
    path: Path,
    result: PeriodicDoubleHarrisParameterSweepResult,
) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(label) for label in result.case_label.tolist()]
    indices = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    axes[0, 0].plot(indices, result.fitted_early_growth_rate, "o-", color="tab:blue")
    axes[0, 0].set_title("early fitted growth")
    axes[0, 0].set_ylabel(r"$\hat{\gamma}$")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(indices, result.max_growth_factor, "o-", label="state norm")
    axes[0, 1].plot(
        indices,
        result.reconnected_flux_amplification,
        "s-",
        label="dominant flux",
    )
    axes[0, 1].plot(
        indices,
        result.island_width_amplification,
        "^-",
        label="island width",
    )
    axes[0, 1].set_title("response amplification")
    axes[0, 1].set_yscale("log")
    axes[0, 1].legend(fontsize="small", loc="best")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(
        indices,
        result.relative_energy_increase,
        "o-",
        color="tab:green",
        label="relative energy increase",
    )
    axes[1, 0].set_title("energy gate")
    axes[1, 0].set_ylabel("relative increase")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    axes[1, 1].plot(indices, result.max_current_density_linf, "o-", label=r"$||j||_\infty$")
    axes[1, 1].plot(indices, result.max_x_point_count, "s-", label="max X count")
    axes[1, 1].plot(indices, result.max_o_point_count, "^-", label="max O count")
    axes[1, 1].set_title("current and critical points")
    axes[1, 1].legend(fontsize="small")
    axes[1, 1].grid(True, alpha=0.3)

    for axis in axes.ravel():
        axis.set_xticks(indices)
        axis.set_xticklabels(labels, rotation=25, ha="right")
    fig.suptitle(f"Seeded double-Harris parameter sweep: {result.sweep_axis}")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_every_for_interval(dt: float, save_interval: float) -> int:
    return max(1, int(round(save_interval / dt)))


def _resolve_double_harris_duration_label(
    *,
    t_end: float,
    duration_label: str | None,
) -> str:
    if duration_label is not None:
        if not duration_label:
            raise ValueError("duration_label must be non-empty")
        return duration_label
    if t_end < DOUBLE_HARRIS_README_MEDIA_MIN_T_END:
        return "fast_validation"
    return DOUBLE_HARRIS_README_RELEASE_DURATION_LABEL


def _relative_spread(values: np.ndarray) -> float:
    value_array = np.asarray(values, dtype=np.float64)
    if value_array.size < 2:
        return 0.0
    denominator = max(abs(float(np.mean(value_array))), np.finfo(float).eps)
    return float((np.max(value_array) - np.min(value_array)) / denominator)


def _normalized_bridge_perturbation(grid: CartesianGrid) -> ReducedMHDState:
    x, y = grid.mesh()
    length_x, length_y = grid.lengths
    perturbation = ReducedMHDState(
        psi=jnp.cos(2.0 * jnp.pi * x / length_x) * jnp.cos(2.0 * jnp.pi * y / length_y),
        omega=jnp.sin(2.0 * jnp.pi * x / length_x)
        * jnp.sin(2.0 * jnp.pi * y / length_y),
    )
    scale = jnp.sqrt(jnp.mean(perturbation.psi**2) + jnp.mean(perturbation.omega**2))
    return ReducedMHDState(
        psi=perturbation.psi / scale,
        omega=perturbation.omega / scale,
    )


def _array_norm(values) -> float:
    return float(jnp.linalg.norm(jnp.asarray(values).ravel()))


def _validate_timedomain_inputs(
    *,
    shape: tuple[int, int],
    dt: float,
    t_end: float,
    save_every: int,
    real_eigenvalue_imag_tolerance: float,
    min_decay_rate: float,
    max_selected_residual_norm: float,
    max_relative_state_error: float,
    max_relative_decay_rate_error: float,
) -> None:
    if len(shape) != 2 or min(shape) < 4:
        raise ValueError("shape must contain two dimensions, each at least 4")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if t_end <= dt:
        raise ValueError("t_end must be greater than dt")
    steps = round(t_end / dt)
    if steps < 2:
        raise ValueError("t_end/dt must give at least two RK4 steps")
    if save_every < 1:
        raise ValueError("save_every must be >= 1")
    if steps // save_every < 2:
        raise ValueError("save_every must leave at least two saved samples")
    if real_eigenvalue_imag_tolerance <= 0.0:
        raise ValueError("real_eigenvalue_imag_tolerance must be positive")
    if min_decay_rate <= 0.0:
        raise ValueError("min_decay_rate must be positive")
    if max_selected_residual_norm <= 0.0:
        raise ValueError("max_selected_residual_norm must be positive")
    if max_relative_state_error <= 0.0:
        raise ValueError("max_relative_state_error must be positive")
    if max_relative_decay_rate_error <= 0.0:
        raise ValueError("max_relative_decay_rate_error must be positive")


def _validate_nonlinear_bridge_inputs(
    *,
    shape: tuple[int, int],
    dt: float,
    steps: int,
    save_every: int,
    epsilons: tuple[float, ...],
    min_convergence_order: float,
    max_finest_relative_error: float,
) -> None:
    if len(shape) != 2 or min(shape) < 4:
        raise ValueError("shape must contain two dimensions, each at least 4")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if steps < 2:
        raise ValueError("steps must be at least 2")
    if save_every < 1:
        raise ValueError("save_every must be >= 1")
    if steps // min(save_every, steps) < 2:
        raise ValueError("save_every must leave at least two saved samples")
    if len(epsilons) < 3:
        raise ValueError("epsilons must contain at least three values")
    if any(epsilon <= 0.0 for epsilon in epsilons):
        raise ValueError("epsilons must be positive")
    if any(left <= right for left, right in zip(epsilons, epsilons[1:], strict=False)):
        raise ValueError("epsilons must be strictly decreasing")
    if min_convergence_order <= 0.0:
        raise ValueError("min_convergence_order must be positive")
    if max_finest_relative_error <= 0.0:
        raise ValueError("max_finest_relative_error must be positive")


def _validate_double_harris_growth_inputs(
    *,
    shape: tuple[int, int],
    width: float,
    amplitude: float,
    resistivity: float,
    viscosity: float,
    perturbation_amplitude: float,
    dt: float,
    t_end: float,
    save_every: int,
    min_linear_growth_rate: float,
    min_nonlinear_growth_factor: float,
    max_relative_growth_error: float,
    max_relative_grid_error: float,
    max_selected_residual_norm: float,
    max_selected_eigenvalue_imag: float,
) -> None:
    if len(shape) != 2 or min(shape) < 6:
        raise ValueError("shape must contain two dimensions, each at least 6")
    if width <= 0.0:
        raise ValueError("width must be positive")
    if amplitude == 0.0:
        raise ValueError("amplitude must be nonzero")
    if resistivity <= 0.0:
        raise ValueError("resistivity must be positive")
    if viscosity <= 0.0:
        raise ValueError("viscosity must be positive")
    if perturbation_amplitude <= 0.0:
        raise ValueError("perturbation_amplitude must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if t_end <= dt:
        raise ValueError("t_end must be greater than dt")
    if save_every < 1:
        raise ValueError("save_every must be >= 1")
    if round(t_end / dt) // save_every < 4:
        raise ValueError("save_every must leave at least four saved samples")
    if min_linear_growth_rate <= 0.0:
        raise ValueError("min_linear_growth_rate must be positive")
    if min_nonlinear_growth_factor <= 1.0:
        raise ValueError("min_nonlinear_growth_factor must be greater than one")
    if max_relative_growth_error <= 0.0:
        raise ValueError("max_relative_growth_error must be positive")
    if max_relative_grid_error <= 0.0:
        raise ValueError("max_relative_grid_error must be positive")
    if max_selected_residual_norm <= 0.0:
        raise ValueError("max_selected_residual_norm must be positive")
    if max_selected_eigenvalue_imag <= 0.0:
        raise ValueError("max_selected_eigenvalue_imag must be positive")


def _validate_double_harris_seeded_long_run_inputs(
    *,
    shape: tuple[int, int],
    width: float,
    amplitude: float,
    resistivity: float,
    viscosity: float,
    perturbation_amplitude: float,
    perturbation_mode: tuple[int, int],
    dt: float,
    t_end: float,
    save_every: int,
    fit_window: tuple[float, float],
    min_saved_samples: int,
    min_early_growth_rate: float,
    min_early_growth_factor: float,
    min_max_growth_factor: float,
    min_reconnected_flux_amplification: float,
    min_island_width_amplification: float,
    max_relative_energy_increase: float,
) -> None:
    if len(shape) != 2 or shape[0] < 8 or shape[1] < 8:
        raise ValueError("shape must contain two dimensions >= 8")
    if width <= 0.0:
        raise ValueError("width must be positive")
    if amplitude == 0.0:
        raise ValueError("amplitude must be nonzero")
    if resistivity < 0.0 or viscosity < 0.0:
        raise ValueError("resistivity and viscosity must be non-negative")
    if perturbation_amplitude <= 0.0:
        raise ValueError("perturbation_amplitude must be positive")
    if len(perturbation_mode) != 2 or perturbation_mode == (0, 0):
        raise ValueError("perturbation_mode must be a nonzero two-index mode")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if t_end <= 0.0:
        raise ValueError("t_end must be positive")
    steps = round(t_end / dt)
    if steps < 2:
        raise ValueError("t_end / dt must allow at least two RK4 steps")
    if save_every <= 0 or save_every > steps:
        raise ValueError("save_every must be positive and no larger than steps")
    fit_start, fit_stop = fit_window
    if fit_start < 0.0 or fit_stop <= fit_start:
        raise ValueError("fit_window must be ordered and non-negative")
    if fit_stop > t_end:
        raise ValueError("fit_window stop must not exceed t_end")
    saved_fit_count = 1 + sum(
        1
        for step_index in range(steps)
        if (step_index + 1) % save_every == 0
        and fit_start <= (step_index + 1) * dt <= fit_stop
    )
    if saved_fit_count < 3:
        raise ValueError("fit_window must include at least three saved samples")
    if min_saved_samples < 3:
        raise ValueError("min_saved_samples must be at least three")
    if min_early_growth_rate <= 0.0:
        raise ValueError("min_early_growth_rate must be positive")
    if min_early_growth_factor <= 1.0:
        raise ValueError("min_early_growth_factor must exceed one")
    if min_max_growth_factor <= 1.0:
        raise ValueError("min_max_growth_factor must exceed one")
    if min_reconnected_flux_amplification <= 1.0:
        raise ValueError("min_reconnected_flux_amplification must exceed one")
    if min_island_width_amplification <= 1.0:
        raise ValueError("min_island_width_amplification must exceed one")
    if max_relative_energy_increase < 0.0:
        raise ValueError("max_relative_energy_increase must be non-negative")


def _validate_double_harris_convergence_inputs(
    *,
    resolutions: tuple[int, ...],
    dt_values: tuple[float, ...],
    reference_resolution: int,
    reference_dt: float,
    t_end: float,
    save_interval: float,
    fit_window: tuple[float, float],
    min_saved_samples: int,
    min_early_growth_rate: float,
    min_early_growth_factor: float,
    min_max_growth_factor: float,
    max_relative_energy_increase: float,
    max_relative_growth_rate_spread: float,
    max_relative_max_growth_spread: float,
    max_relative_flux_amplification_spread: float,
    max_relative_width_amplification_spread: float,
) -> None:
    if len(resolutions) < 2:
        raise ValueError("resolutions must contain at least two entries")
    if any(resolution < 8 for resolution in resolutions):
        raise ValueError("resolutions must be >= 8")
    if len(set(resolutions)) != len(resolutions):
        raise ValueError("resolutions must be unique")
    if len(dt_values) < 2:
        raise ValueError("dt_values must contain at least two entries")
    if any(dt_value <= 0.0 for dt_value in dt_values):
        raise ValueError("dt_values must be positive")
    if len(set(dt_values)) != len(dt_values):
        raise ValueError("dt_values must be unique")
    if reference_resolution < 8:
        raise ValueError("reference_resolution must be >= 8")
    if reference_dt <= 0.0:
        raise ValueError("reference_dt must be positive")
    if t_end <= 0.0:
        raise ValueError("t_end must be positive")
    if save_interval <= 0.0:
        raise ValueError("save_interval must be positive")
    if save_interval > t_end:
        raise ValueError("save_interval must not exceed t_end")
    fit_start, fit_stop = fit_window
    if fit_start < 0.0 or fit_stop <= fit_start:
        raise ValueError("fit_window must be ordered and non-negative")
    if fit_stop > t_end:
        raise ValueError("fit_window stop must not exceed t_end")
    for dt_value in (reference_dt, *dt_values):
        save_every = _save_every_for_interval(dt_value, save_interval)
        steps = round(t_end / dt_value)
        if save_every > steps:
            raise ValueError("save_interval leaves no saved samples")
        saved_fit_count = 1 + sum(
            1
            for step_index in range(steps)
            if (step_index + 1) % save_every == 0
            and fit_start <= (step_index + 1) * dt_value <= fit_stop
        )
        if saved_fit_count < 3:
            raise ValueError("fit_window must include at least three saved samples")
    if min_saved_samples < 3:
        raise ValueError("min_saved_samples must be at least three")
    if min_early_growth_rate <= 0.0:
        raise ValueError("min_early_growth_rate must be positive")
    if min_early_growth_factor <= 1.0:
        raise ValueError("min_early_growth_factor must exceed one")
    if min_max_growth_factor <= 1.0:
        raise ValueError("min_max_growth_factor must exceed one")
    if max_relative_energy_increase < 0.0:
        raise ValueError("max_relative_energy_increase must be non-negative")
    if max_relative_growth_rate_spread <= 0.0:
        raise ValueError("max_relative_growth_rate_spread must be positive")
    if max_relative_max_growth_spread <= 0.0:
        raise ValueError("max_relative_max_growth_spread must be positive")
    if max_relative_flux_amplification_spread <= 0.0:
        raise ValueError("max_relative_flux_amplification_spread must be positive")
    if max_relative_width_amplification_spread <= 0.0:
        raise ValueError("max_relative_width_amplification_spread must be positive")


def _validate_double_harris_parameter_sweep_inputs(
    *,
    shape: tuple[int, int],
    sweep_axis: str,
    modes: tuple[tuple[int, int], ...],
    widths: tuple[float, ...],
    resistivities: tuple[float, ...],
    viscosity_values: tuple[float, ...] | None,
    width: float,
    amplitude: float,
    resistivity: float,
    viscosity: float,
    perturbation_amplitude: float,
    perturbation_mode: tuple[int, int],
    dt: float,
    t_end: float,
    save_interval: float,
    fit_window: tuple[float, float],
    min_saved_samples: int,
    min_early_growth_rate: float,
    min_early_growth_factor: float,
    min_max_growth_factor: float,
    min_reconnected_flux_amplification: float,
    min_island_width_amplification: float,
    max_relative_energy_increase: float,
    max_relative_growth_rate_spread: float,
    max_relative_max_growth_spread: float,
) -> None:
    if sweep_axis not in {"mode", "width", "resistivity"}:
        raise ValueError("sweep_axis must be one of: mode, width, resistivity")
    if len(shape) != 2 or shape[0] < 8 or shape[1] < 8:
        raise ValueError("shape must contain two dimensions >= 8")
    if len(modes) < 2:
        raise ValueError("modes must contain at least two entries")
    if any(len(mode) != 2 or mode == (0, 0) for mode in modes):
        raise ValueError("modes must be nonzero two-index modes")
    if len(set(modes)) != len(modes):
        raise ValueError("modes must be unique")
    if len(widths) < 2:
        raise ValueError("widths must contain at least two entries")
    if any(case_width <= 0.0 for case_width in widths):
        raise ValueError("widths must be positive")
    if len(set(widths)) != len(widths):
        raise ValueError("widths must be unique")
    if len(resistivities) < 2:
        raise ValueError("resistivities must contain at least two entries")
    if any(case_resistivity <= 0.0 for case_resistivity in resistivities):
        raise ValueError("resistivities must be positive")
    if len(set(resistivities)) != len(resistivities):
        raise ValueError("resistivities must be unique")
    if viscosity_values is not None:
        if len(viscosity_values) != len(resistivities):
            raise ValueError("viscosity_values must match resistivities length")
        if any(case_viscosity <= 0.0 for case_viscosity in viscosity_values):
            raise ValueError("viscosity_values must be positive")
    if width <= 0.0:
        raise ValueError("width must be positive")
    if amplitude == 0.0:
        raise ValueError("amplitude must be nonzero")
    if resistivity <= 0.0 or viscosity <= 0.0:
        raise ValueError("resistivity and viscosity must be positive")
    if perturbation_amplitude <= 0.0:
        raise ValueError("perturbation_amplitude must be positive")
    if len(perturbation_mode) != 2 or perturbation_mode == (0, 0):
        raise ValueError("perturbation_mode must be a nonzero two-index mode")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if t_end <= 0.0:
        raise ValueError("t_end must be positive")
    if save_interval <= 0.0:
        raise ValueError("save_interval must be positive")
    if save_interval > t_end:
        raise ValueError("save_interval must not exceed t_end")
    save_every = _save_every_for_interval(dt, save_interval)
    steps = round(t_end / dt)
    if steps < 2:
        raise ValueError("t_end / dt must allow at least two RK4 steps")
    if save_every > steps:
        raise ValueError("save_interval leaves no saved samples")
    fit_start, fit_stop = fit_window
    if fit_start < 0.0 or fit_stop <= fit_start:
        raise ValueError("fit_window must be ordered and non-negative")
    if fit_stop > t_end:
        raise ValueError("fit_window stop must not exceed t_end")
    saved_fit_count = 1 + sum(
        1
        for step_index in range(steps)
        if (step_index + 1) % save_every == 0
        and fit_start <= (step_index + 1) * dt <= fit_stop
    )
    if saved_fit_count < 3:
        raise ValueError("fit_window must include at least three saved samples")
    if min_saved_samples < 3:
        raise ValueError("min_saved_samples must be at least three")
    if min_early_growth_rate <= 0.0:
        raise ValueError("min_early_growth_rate must be positive")
    if min_early_growth_factor <= 1.0:
        raise ValueError("min_early_growth_factor must exceed one")
    if min_max_growth_factor <= 1.0:
        raise ValueError("min_max_growth_factor must exceed one")
    if min_reconnected_flux_amplification <= 1.0:
        raise ValueError("min_reconnected_flux_amplification must exceed one")
    if min_island_width_amplification <= 1.0:
        raise ValueError("min_island_width_amplification must exceed one")
    if max_relative_energy_increase < 0.0:
        raise ValueError("max_relative_energy_increase must be non-negative")
    if max_relative_growth_rate_spread <= 0.0:
        raise ValueError("max_relative_growth_rate_spread must be positive")
    if max_relative_max_growth_spread <= 0.0:
        raise ValueError("max_relative_max_growth_spread must be positive")


# ---------------------------------------------------------------------------
# Spatially varying effective-resistivity forward model & H-anomaly helpers
# ---------------------------------------------------------------------------


def gaussian_blob_state(
    grid: CartesianGrid, amplitude: float, sigma: float, center: tuple[float, float]
) -> ReducedMHDState:
    """Return a localized Gaussian flux structure with zero initial flow."""
    x, y = grid.mesh()
    radius2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
    psi = amplitude * jnp.exp(-radius2 / (2.0 * sigma**2))
    return ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))


def field_eta_rhs(
    state: ReducedMHDState,
    eta_field: jnp.ndarray,
    viscosity: float,
    lengths: tuple[float, float],
) -> ReducedMHDState:
    """Reduced-MHD RHS with a 2D resistivity field ``eta(x, y)``."""
    from mhx.equations.reduced_mhd import poisson_bracket, stream_function
    from mhx.numerics.spectral import laplacian

    phi = stream_function(state.omega, lengths=lengths)
    lap_psi = laplacian(state.psi, lengths=lengths)
    lap_omega = laplacian(state.omega, lengths=lengths)
    dpsi = -poisson_bracket(phi, state.psi, lengths=lengths) + eta_field * lap_psi
    domega = (
        -poisson_bracket(phi, state.omega, lengths=lengths)
        + poisson_bracket(state.psi, lap_psi, lengths=lengths)
        + viscosity * lap_omega
    )
    return ReducedMHDState(psi=dpsi, omega=domega)


def advance_field_eta_block(
    state: ReducedMHDState,
    eta_field: jnp.ndarray,
    viscosity: float,
    lengths: tuple[float, float],
    dt: float,
    steps: int,
) -> ReducedMHDState:
    """Advance ``steps`` explicit RK4 steps with a fixed 2D resistivity field."""

    def step_fn(carry: ReducedMHDState, _: object) -> tuple[ReducedMHDState, None]:
        s = carry
        k1 = field_eta_rhs(s, eta_field, viscosity, lengths)
        s2 = ReducedMHDState(psi=s.psi + 0.5 * dt * k1.psi, omega=s.omega + 0.5 * dt * k1.omega)
        k2 = field_eta_rhs(s2, eta_field, viscosity, lengths)
        s3 = ReducedMHDState(psi=s.psi + 0.5 * dt * k2.psi, omega=s.omega + 0.5 * dt * k2.omega)
        k3 = field_eta_rhs(s3, eta_field, viscosity, lengths)
        s4 = ReducedMHDState(psi=s.psi + dt * k3.psi, omega=s.omega + dt * k3.omega)
        k4 = field_eta_rhs(s4, eta_field, viscosity, lengths)
        psi_next = s.psi + (dt / 6.0) * (k1.psi + 2.0 * k2.psi + 2.0 * k3.psi + k4.psi)
        omega_next = s.omega + (dt / 6.0) * (
            k1.omega + 2.0 * k2.omega + 2.0 * k3.omega + k4.omega
        )
        return ReducedMHDState(psi=psi_next, omega=omega_next), None

    final, _ = jax.lax.scan(step_fn, state, None, length=steps)
    return final


def simulate_field_eta_fields(
    eta_field: jnp.ndarray,
    viscosity: float,
    lengths: tuple[float, float],
    dt: float,
    steps_per_obs: int,
    num_obs: int,
    psi0: jnp.ndarray,
    omega0: jnp.ndarray,
) -> jnp.ndarray:
    """Advance the spatial-resistivity solver and return ``psi`` at every observation time."""

    def advance(state: ReducedMHDState, _: object) -> tuple[ReducedMHDState, jnp.ndarray]:
        state = advance_field_eta_block(state, eta_field, viscosity, lengths, dt, steps_per_obs)
        return state, state.psi

    initial = ReducedMHDState(psi=psi0, omega=omega0)
    _, psi_stack = jax.lax.scan(advance, initial, None, length=num_obs)
    return jnp.concatenate([psi0[None], psi_stack])


def simulate_field_eta_observables(
    eta_field: jnp.ndarray,
    viscosity: float,
    lengths: tuple[float, float],
    dt: float,
    steps_per_obs: int,
    num_obs: int,
    probe_xy: jnp.ndarray,
    psi0: jnp.ndarray,
    omega0: jnp.ndarray,
    *,
    lower: tuple[float, float] = (0.0, 0.0),
) -> jnp.ndarray:
    """Return probe readings ``(num_obs + 1, K, 3)`` with channels ``[psi, j, eta*j]``."""
    from functools import partial

    from mhx.diagnostics.reduced_mhd import bilinear_sample_periodic

    psi_stack = simulate_field_eta_fields(
        eta_field, viscosity, lengths, dt, steps_per_obs, num_obs, psi0, omega0
    )
    j_stack = jax.vmap(partial(current_density, lengths=lengths))(psi_stack)
    psi_probes = jax.vmap(lambda f: bilinear_sample_periodic(f, probe_xy, lengths, lower=lower))(
        psi_stack
    )
    j_probes = jax.vmap(lambda f: bilinear_sample_periodic(f, probe_xy, lengths, lower=lower))(
        j_stack
    )
    eta_probes = bilinear_sample_periodic(eta_field, probe_xy, lengths, lower=lower)
    eta_j_probes = eta_probes[None, :] * j_probes
    return jnp.stack([psi_probes, j_probes, eta_j_probes], axis=-1)


def build_h_eta_field(
    theta: jnp.ndarray,
    mesh: tuple[jnp.ndarray, jnp.ndarray],
    lengths: tuple[float, float],
    det_center: tuple[float, float],
    eta0: float,
    sigma_min: float,
) -> jnp.ndarray:
    """Return ``eta0 + A * H(x, y)`` where ``H`` is built from three Gaussian bars."""
    amplitude = jnp.clip(theta[0], min=0.0)
    dx = jnp.clip(theta[1], -lengths[0] / 4.0, lengths[0] / 4.0)
    dy = jnp.clip(theta[2], -lengths[1] / 4.0, lengths[1] / 4.0)
    d = jnp.clip(theta[3], min=sigma_min)
    sw = jnp.clip(theta[4], min=sigma_min)
    sh = jnp.clip(theta[5], min=sigma_min)
    s_len = jnp.clip(theta[6], min=sigma_min)
    st = jnp.clip(theta[7], min=sigma_min)
    cx = det_center[0] + dx
    cy = det_center[1] + dy
    x, y = mesh

    def vertical_bar(center_x: jnp.ndarray) -> jnp.ndarray:
        return jnp.exp(
            -(((x - center_x) ** 2) / (2.0 * sw**2) + ((y - cy) ** 2) / (2.0 * sh**2))
        )

    crossbar = jnp.exp(-(((x - cx) ** 2) / (2.0 * s_len**2) + ((y - cy) ** 2) / (2.0 * st**2)))
    return eta0 + amplitude * (vertical_bar(cx - d) + vertical_bar(cx + d) + crossbar)


def h_truth_theta(
    a: float, d: float, sw: float, sh: float, s_len: float, st: float
) -> jnp.ndarray:
    """Return the truth H parameter vector, centered on the structure."""
    return jnp.asarray([a, 0.0, 0.0, d, sw, sh, s_len, st], dtype=jnp.float64)


def decode_h_eta_params(
    theta: jnp.ndarray, det_center: tuple[float, float], lengths: tuple[float, float]
) -> dict[str, float]:
    """Return physical H-anomaly parameters for reporting."""
    return {
        "A": float(jnp.clip(theta[0], min=0.0)),
        "cx": det_center[0] + float(jnp.clip(theta[1], -lengths[0] / 4.0, lengths[0] / 4.0)),
        "cy": det_center[1] + float(jnp.clip(theta[2], -lengths[1] / 4.0, lengths[1] / 4.0)),
        "d": float(jnp.clip(theta[3], min=0.0)),
        "sw": float(jnp.clip(theta[4], min=0.0)),
        "sh": float(jnp.clip(theta[5], min=0.0)),
        "sL": float(jnp.clip(theta[6], min=0.0)),
        "st": float(jnp.clip(theta[7], min=0.0)),
    }

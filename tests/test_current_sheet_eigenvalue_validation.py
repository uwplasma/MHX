from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from mhx.benchmarks import (
    PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA,
    PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA,
    PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA,
    PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA,
    PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA,
    PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA,
    PERIODIC_DOUBLE_HARRIS_PROMOTION_SCHEMA,
    PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA,
    assess_periodic_double_harris_promotion,
    current_sheet,
    double_harris_seeded_long_run_presets,
    run_periodic_current_sheet_eigenvalue_validation,
    run_periodic_current_sheet_nonlinear_bridge_validation,
    run_periodic_current_sheet_timedomain_validation,
    run_periodic_double_harris_convergence_validation,
    run_periodic_double_harris_nonlinear_growth_validation,
    run_periodic_double_harris_parameter_sweep_validation,
    run_periodic_double_harris_seeded_long_run_validation,
    write_periodic_current_sheet_eigenvalue_validation,
    write_periodic_current_sheet_nonlinear_bridge_validation,
    write_periodic_current_sheet_timedomain_validation,
    write_periodic_double_harris_convergence_validation,
    write_periodic_double_harris_nonlinear_growth_validation,
    write_periodic_double_harris_parameter_sweep_validation,
    write_periodic_double_harris_promotion_report,
    write_periodic_double_harris_seeded_long_run_validation,
)
from mhx.benchmarks.current_sheet import _fine_mode_overlap
from mhx.cli.main import app


def test_periodic_current_sheet_eigenvalue_gate() -> None:
    result = run_periodic_current_sheet_eigenvalue_validation(shape=(6, 6))
    assert result.diagnostics["schema"] == PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA
    assert result.validation["passed"] is True
    assert result.matrix.shape == (72, 72)
    assert result.gauge_mode_count >= 2
    assert result.max_real_part < 1.0e-9
    assert (
        result.max_non_gauge_real_part
        <= result.validation["thresholds"]["max_allowed_non_gauge_real_part"]
    )
    assert result.selected_residual_norm < 1.0e-9
    assert np.isfinite(result.eigenvalues.real).all()
    assert np.isfinite(result.eigenvalues.imag).all()


def test_double_harris_media_duration_presets_are_labeled() -> None:
    presets = double_harris_seeded_long_run_presets()
    media = presets["readme_release_media"]
    ci_fast = presets["ci_fast"]

    assert media["duration_label"] == "readme_release_media"
    assert media["t_end"] > media["documented_minimum_t_end"]
    assert media["save_every"] < round(media["t_end"] / 0.01)
    assert ci_fast["duration_label"] == "ci_fast"
    assert ci_fast["t_end"] < ci_fast["documented_minimum_t_end"]
    assert ci_fast["min_max_growth_factor"] == pytest.approx(1.2)


def test_periodic_current_sheet_timedomain_replays_eigenmode() -> None:
    result = run_periodic_current_sheet_timedomain_validation(shape=(6, 6), t_end=2.5)
    assert result.diagnostics["schema"] == PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.times.shape == result.amplitudes.shape
    assert result.exact_amplitudes.shape == result.amplitudes.shape
    assert result.relative_state_error.shape == result.amplitudes.shape
    assert result.selected_eigenvalue < 0.0
    np.testing.assert_allclose(
        result.fitted_decay_rate,
        result.selected_eigenvalue,
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert float(np.max(result.relative_state_error)) < 1.0e-8
    assert result.amplitudes[-1] < result.amplitudes[0]


def test_periodic_current_sheet_timedomain_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        run_periodic_current_sheet_timedomain_validation(shape=(3, 6))
    with pytest.raises(ValueError, match="dt"):
        run_periodic_current_sheet_timedomain_validation(dt=0.0)
    with pytest.raises(ValueError, match="t_end"):
        run_periodic_current_sheet_timedomain_validation(t_end=0.01)
    with pytest.raises(ValueError, match="save_every"):
        run_periodic_current_sheet_timedomain_validation(save_every=0)
    with pytest.raises(ValueError, match="real_eigenvalue_imag_tolerance"):
        run_periodic_current_sheet_timedomain_validation(real_eigenvalue_imag_tolerance=0.0)
    with pytest.raises(RuntimeError, match="no real decaying eigenpair"):
        run_periodic_current_sheet_timedomain_validation(shape=(6, 6), min_decay_rate=10.0)


def test_periodic_current_sheet_nonlinear_bridge_is_second_order() -> None:
    result = run_periodic_current_sheet_nonlinear_bridge_validation(shape=(6, 6))
    assert result.diagnostics["schema"] == PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.epsilons.shape == result.relative_errors.shape
    assert np.all(np.diff(result.relative_errors) < 0.0)
    np.testing.assert_allclose(
        result.convergence_order,
        2.0,
        rtol=0.02,
        atol=0.02,
    )
    assert result.finest_relative_error < 1.0e-7
    assert result.tangent_norm > 0.0


def test_periodic_double_harris_nonlinear_growth_gate() -> None:
    result = run_periodic_double_harris_nonlinear_growth_validation()
    assert result.diagnostics["schema"] == PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.selected_eigenvalue.real > 0.0
    assert result.fitted_growth_rate > 0.0
    assert result.growth_factor > 2.0
    assert result.relative_growth_error < 1.0e-3
    # Converged rate of this sheet: 128 and 256 points across give 0.091041.
    assert result.selected_eigenvalue.real == pytest.approx(0.091041, rel=0.01)
    assert result.time.shape == result.perturbation_norm.shape
    assert result.perturbation_norm[-1] > result.perturbation_norm[0]


def test_periodic_double_harris_nonlinear_growth_rejects_a_coarse_grid() -> None:
    """On 8 points across, the rate is 0.32 instead of 0.091."""
    result = run_periodic_double_harris_nonlinear_growth_validation(shape=(8, 6))
    assert result.selected_eigenvalue.real > 0.3
    failed = [name for name, ok in result.validation["checks"].items() if not ok]
    assert failed == ["linear_growth_rate_is_grid_converged"]
    assert result.validation["passed"] is False


def test_periodic_double_harris_nonlinear_growth_rejects_a_stable_fine_grid(monkeypatch) -> None:
    """A fine rate of exactly zero fails the gate, does not raise and gives valid JSON."""
    dense_matrix = current_sheet._dense_matrix

    def stable_on_the_fine_grid(operator):
        matrix = dense_matrix(operator)
        return matrix if len(matrix) == 2 * 8 * 6 else np.zeros_like(matrix)

    monkeypatch.setattr(current_sheet, "_dense_matrix", stable_on_the_fine_grid)
    result = run_periodic_double_harris_nonlinear_growth_validation(shape=(8, 6))
    assert result.validation["checks"]["linear_growth_rate_is_grid_converged"] is False
    assert result.validation["passed"] is False
    assert result.diagnostics["relative_grid_error"] is None
    json.dumps(result.diagnostics, allow_nan=False)
    json.dumps(result.validation, allow_nan=False)


def test_fine_mode_overlap_separates_modes() -> None:
    x, y = np.meshgrid(np.arange(16) * np.pi / 8, np.arange(6) * np.pi / 3, indexing="ij")
    fine = np.stack([np.stack([np.cos(x) * f(y)] * 2) for f in (np.cos, np.sin)], axis=-1)
    fine = fine.reshape(-1, 2)

    def mode(profile: np.ndarray) -> np.ndarray:
        shifted = profile.reshape(8, 2, 6).mean(axis=1)
        return np.stack([shifted, shifted]).ravel()

    assert _fine_mode_overlap(mode(np.cos(x) * np.cos(y + 0.7)), fine, (8, 6)) > 0.999
    assert _fine_mode_overlap(mode(np.sin(x) * np.cos(y + 0.7)), fine, (8, 6)) < 1.0e-6


def test_periodic_double_harris_nonlinear_growth_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        run_periodic_double_harris_nonlinear_growth_validation(shape=(5, 8))
    with pytest.raises(ValueError, match="width"):
        run_periodic_double_harris_nonlinear_growth_validation(width=0.0)
    with pytest.raises(ValueError, match="amplitude"):
        run_periodic_double_harris_nonlinear_growth_validation(amplitude=0.0)
    with pytest.raises(ValueError, match="resistivity"):
        run_periodic_double_harris_nonlinear_growth_validation(resistivity=0.0)
    with pytest.raises(ValueError, match="viscosity"):
        run_periodic_double_harris_nonlinear_growth_validation(viscosity=0.0)
    with pytest.raises(ValueError, match="perturbation_amplitude"):
        run_periodic_double_harris_nonlinear_growth_validation(perturbation_amplitude=0.0)
    with pytest.raises(ValueError, match="dt"):
        run_periodic_double_harris_nonlinear_growth_validation(dt=0.0)
    with pytest.raises(ValueError, match="t_end"):
        run_periodic_double_harris_nonlinear_growth_validation(t_end=0.001)
    with pytest.raises(ValueError, match="save_every"):
        run_periodic_double_harris_nonlinear_growth_validation(save_every=0)
    with pytest.raises(ValueError, match="at least four"):
        run_periodic_double_harris_nonlinear_growth_validation(t_end=0.1, save_every=100)
    with pytest.raises(ValueError, match="min_linear_growth_rate"):
        run_periodic_double_harris_nonlinear_growth_validation(min_linear_growth_rate=0.0)
    with pytest.raises(ValueError, match="min_nonlinear_growth_factor"):
        run_periodic_double_harris_nonlinear_growth_validation(
            min_nonlinear_growth_factor=1.0
        )
    with pytest.raises(ValueError, match="max_relative_growth_error"):
        run_periodic_double_harris_nonlinear_growth_validation(max_relative_growth_error=0.0)
    with pytest.raises(ValueError, match="max_relative_grid_error"):
        run_periodic_double_harris_nonlinear_growth_validation(max_relative_grid_error=0.0)
    with pytest.raises(ValueError, match="max_selected_residual_norm"):
        run_periodic_double_harris_nonlinear_growth_validation(
            max_selected_residual_norm=0.0
        )
    with pytest.raises(ValueError, match="max_selected_eigenvalue_imag"):
        run_periodic_double_harris_nonlinear_growth_validation(
            max_selected_eigenvalue_imag=0.0
        )
    with pytest.raises(RuntimeError, match="no unstable"):
        run_periodic_double_harris_nonlinear_growth_validation(
            shape=(8, 8),
            min_linear_growth_rate=10.0,
        )


def test_periodic_double_harris_seeded_long_run_gate() -> None:
    result = run_periodic_double_harris_seeded_long_run_validation(
        shape=(16, 16),
        t_end=10.0,
        save_every=100,
        fit_window=(0.0, 6.0),
        min_max_growth_factor=1.2,
    )
    assert result.diagnostics["schema"] == PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.time.shape == result.perturbation_norm.shape
    assert result.reconnected_flux.shape == result.time.shape
    assert result.seed_mode_reconnected_flux.shape == result.time.shape
    assert result.rutherford_island_width.shape == result.time.shape
    assert result.dominant_flux_mode_x.shape == result.time.shape
    assert result.dominant_flux_mode_y.shape == result.time.shape
    assert result.magnetic_energy.shape == result.time.shape
    assert result.kinetic_energy.shape == result.time.shape
    assert result.total_energy.shape == result.time.shape
    assert result.current_density_linf.shape == result.time.shape
    assert result.x_point_count.shape == result.time.shape
    assert result.o_point_count.shape == result.time.shape
    # In a periodic box X and O points come in equal numbers: one pair per sheet.
    assert np.array_equal(result.x_point_count, np.full(result.time.shape, 2))
    assert np.array_equal(result.o_point_count, result.x_point_count)
    assert result.fitted_early_growth_rate > 0.0
    assert result.early_growth_factor > 1.0
    assert result.reconnected_flux_amplification > 1.0
    assert result.island_width_amplification > 1.0
    assert result.validation["checks"]["reconnected_flux_amplifies"] is True
    assert result.validation["checks"]["island_width_amplifies"] is True
    assert np.max(result.total_energy) <= result.total_energy[0] * (1.0 + 1.0e-8)


def test_periodic_double_harris_seeded_long_run_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        run_periodic_double_harris_seeded_long_run_validation(shape=(6, 8))
    with pytest.raises(ValueError, match="width"):
        run_periodic_double_harris_seeded_long_run_validation(width=0.0)
    with pytest.raises(ValueError, match="amplitude"):
        run_periodic_double_harris_seeded_long_run_validation(amplitude=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        run_periodic_double_harris_seeded_long_run_validation(resistivity=-1.0)
    with pytest.raises(ValueError, match="perturbation_amplitude"):
        run_periodic_double_harris_seeded_long_run_validation(perturbation_amplitude=0.0)
    with pytest.raises(ValueError, match="perturbation_mode"):
        run_periodic_double_harris_seeded_long_run_validation(perturbation_mode=(0, 0))
    with pytest.raises(ValueError, match="dt"):
        run_periodic_double_harris_seeded_long_run_validation(dt=0.0)
    with pytest.raises(ValueError, match="t_end"):
        run_periodic_double_harris_seeded_long_run_validation(t_end=0.0)
    with pytest.raises(ValueError, match="at least two"):
        run_periodic_double_harris_seeded_long_run_validation(t_end=0.001, dt=0.01)
    with pytest.raises(ValueError, match="save_every"):
        run_periodic_double_harris_seeded_long_run_validation(save_every=0)
    with pytest.raises(ValueError, match="ordered"):
        run_periodic_double_harris_seeded_long_run_validation(fit_window=(2.0, 1.0))
    with pytest.raises(ValueError, match="must not exceed"):
        run_periodic_double_harris_seeded_long_run_validation(fit_window=(0.0, 161.0))
    with pytest.raises(ValueError, match="at least three"):
        run_periodic_double_harris_seeded_long_run_validation(
            t_end=2.0,
            save_every=200,
            fit_window=(0.0, 1.0),
        )
    with pytest.raises(ValueError, match="min_saved_samples"):
        run_periodic_double_harris_seeded_long_run_validation(min_saved_samples=2)
    with pytest.raises(ValueError, match="min_early_growth_rate"):
        run_periodic_double_harris_seeded_long_run_validation(min_early_growth_rate=0.0)
    with pytest.raises(ValueError, match="min_early_growth_factor"):
        run_periodic_double_harris_seeded_long_run_validation(min_early_growth_factor=1.0)
    with pytest.raises(ValueError, match="min_max_growth_factor"):
        run_periodic_double_harris_seeded_long_run_validation(min_max_growth_factor=1.0)
    with pytest.raises(ValueError, match="min_reconnected_flux_amplification"):
        run_periodic_double_harris_seeded_long_run_validation(
            min_reconnected_flux_amplification=1.0
        )
    with pytest.raises(ValueError, match="min_island_width_amplification"):
        run_periodic_double_harris_seeded_long_run_validation(
            min_island_width_amplification=1.0
        )
    with pytest.raises(ValueError, match="max_relative_energy_increase"):
        run_periodic_double_harris_seeded_long_run_validation(
            max_relative_energy_increase=-1.0
        )


@pytest.mark.slow
def test_periodic_double_harris_convergence_gate() -> None:
    result = run_periodic_double_harris_convergence_validation(
        resolutions=(16, 18),
        dt_values=(0.02, 0.01),
        reference_resolution=16,
        t_end=6.0,
        fit_window=(0.0, 3.0),
        max_relative_growth_rate_spread=2.0,
    )
    assert result.diagnostics["schema"] == PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.case_kind.shape == (4,)
    assert result.resolution.shape == result.dt.shape
    assert result.fitted_early_growth_rate.shape == result.dt.shape
    assert result.reconnected_flux_amplification.shape == result.dt.shape
    assert result.island_width_amplification.shape == result.dt.shape
    assert np.isfinite(result.fitted_early_growth_rate).all()
    assert np.isfinite(result.reconnected_flux_amplification).all()
    assert np.isfinite(result.island_width_amplification).all()
    assert np.isfinite(result.max_growth_factor).all()
    assert set(result.case_kind.tolist()) == {"resolution", "timestep"}
    assert np.all(result.fitted_early_growth_rate > 0.0)
    assert np.all(result.max_growth_factor > 1.0)
    diagnostics = result.validation["diagnostics"]
    thresholds = result.validation["thresholds"]
    assert diagnostics["case_count"] == 4
    assert sum(result.case_kind == "resolution") == 2
    assert sum(result.case_kind == "timestep") == 2
    assert (
        diagnostics["resolution_growth_rate_spread"]
        <= thresholds["max_relative_growth_rate_spread"]
    )
    assert (
        diagnostics["timestep_growth_rate_spread"]
        <= thresholds["max_relative_growth_rate_spread"]
    )
    assert (
        diagnostics["resolution_max_growth_spread"]
        <= thresholds["max_relative_max_growth_spread"]
    )
    assert (
        diagnostics["resolution_flux_amplification_spread"]
        <= thresholds["max_relative_flux_amplification_spread"]
    )
    assert (
        diagnostics["timestep_flux_amplification_spread"]
        <= thresholds["max_relative_flux_amplification_spread"]
    )
    assert (
        diagnostics["resolution_width_amplification_spread"]
        <= thresholds["max_relative_width_amplification_spread"]
    )
    assert (
        diagnostics["timestep_width_amplification_spread"]
        <= thresholds["max_relative_width_amplification_spread"]
    )
    assert (
        diagnostics["timestep_max_growth_spread"]
        <= thresholds["max_relative_max_growth_spread"]
    )


def test_periodic_double_harris_convergence_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="resolutions"):
        run_periodic_double_harris_convergence_validation(resolutions=(16,))
    with pytest.raises(ValueError, match="resolutions"):
        run_periodic_double_harris_convergence_validation(resolutions=(6, 16))
    with pytest.raises(ValueError, match="unique"):
        run_periodic_double_harris_convergence_validation(resolutions=(16, 16))
    with pytest.raises(ValueError, match="dt_values"):
        run_periodic_double_harris_convergence_validation(dt_values=(0.01,))
    with pytest.raises(ValueError, match="positive"):
        run_periodic_double_harris_convergence_validation(dt_values=(0.02, 0.0))
    with pytest.raises(ValueError, match="unique"):
        run_periodic_double_harris_convergence_validation(dt_values=(0.02, 0.02))
    with pytest.raises(ValueError, match="reference_resolution"):
        run_periodic_double_harris_convergence_validation(reference_resolution=6)
    with pytest.raises(ValueError, match="reference_dt"):
        run_periodic_double_harris_convergence_validation(reference_dt=0.0)
    with pytest.raises(ValueError, match="t_end"):
        run_periodic_double_harris_convergence_validation(t_end=0.0)
    with pytest.raises(ValueError, match="save_interval"):
        run_periodic_double_harris_convergence_validation(save_interval=0.0)
    with pytest.raises(ValueError, match="must not exceed"):
        run_periodic_double_harris_convergence_validation(save_interval=9.0, t_end=8.0)
    with pytest.raises(ValueError, match="fit_window"):
        run_periodic_double_harris_convergence_validation(fit_window=(2.0, 1.0))
    with pytest.raises(ValueError, match="must not exceed"):
        run_periodic_double_harris_convergence_validation(fit_window=(0.0, 9.0))
    with pytest.raises(ValueError, match="at least three"):
        run_periodic_double_harris_convergence_validation(
            t_end=2.0,
            fit_window=(0.0, 1.0),
            save_interval=1.0,
        )
    with pytest.raises(ValueError, match="min_saved_samples"):
        run_periodic_double_harris_convergence_validation(min_saved_samples=2)
    with pytest.raises(ValueError, match="min_early_growth_rate"):
        run_periodic_double_harris_convergence_validation(min_early_growth_rate=0.0)
    with pytest.raises(ValueError, match="min_early_growth_factor"):
        run_periodic_double_harris_convergence_validation(min_early_growth_factor=1.0)
    with pytest.raises(ValueError, match="min_max_growth_factor"):
        run_periodic_double_harris_convergence_validation(min_max_growth_factor=1.0)
    with pytest.raises(ValueError, match="max_relative_energy_increase"):
        run_periodic_double_harris_convergence_validation(
            max_relative_energy_increase=-1.0
        )
    with pytest.raises(ValueError, match="max_relative_growth_rate_spread"):
        run_periodic_double_harris_convergence_validation(
            max_relative_growth_rate_spread=0.0
        )
    with pytest.raises(ValueError, match="max_relative_max_growth_spread"):
        run_periodic_double_harris_convergence_validation(
            max_relative_max_growth_spread=0.0
        )
    with pytest.raises(ValueError, match="max_relative_flux_amplification_spread"):
        run_periodic_double_harris_convergence_validation(
            max_relative_flux_amplification_spread=0.0
        )
    with pytest.raises(ValueError, match="max_relative_width_amplification_spread"):
        run_periodic_double_harris_convergence_validation(
            max_relative_width_amplification_spread=0.0
        )


@pytest.mark.slow
def test_periodic_double_harris_parameter_sweep_gate() -> None:
    result = run_periodic_double_harris_parameter_sweep_validation(
        sweep_axis="width",
        widths=(0.35, 0.4, 0.45),
        t_end=6.0,
        fit_window=(0.0, 3.0),
    )
    assert result.diagnostics["schema"] == PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.sweep_axis == "width"
    assert result.case_index.shape == (3,)
    assert result.case_label.shape == (3,)
    assert result.mode_x.shape == result.width.shape
    assert result.resistivity.shape == result.viscosity.shape
    assert result.fitted_early_growth_rate.shape == result.case_index.shape
    assert result.reconnected_flux_amplification.shape == result.case_index.shape
    assert result.seed_mode_reconnected_flux_amplification.shape == result.case_index.shape
    assert result.max_x_point_count.shape == result.case_index.shape
    assert np.all(result.max_x_point_count == 2) and np.all(result.max_o_point_count == 2)
    assert np.isfinite(result.fitted_early_growth_rate).all()
    assert np.isfinite(result.relative_energy_increase).all()
    assert np.all(result.passed)
    assert np.all(result.fitted_early_growth_rate > 0.0)
    assert np.all(result.max_growth_factor > 1.0)
    assert result.growth_rate_spread <= result.validation["thresholds"][
        "max_relative_growth_rate_spread"
    ]
    assert result.max_growth_spread <= result.validation["thresholds"][
        "max_relative_max_growth_spread"
    ]


@pytest.mark.slow
def test_periodic_double_harris_parameter_sweep_mode_and_resistivity_branches() -> None:
    mode_result = run_periodic_double_harris_parameter_sweep_validation(
        sweep_axis="mode",
        modes=((2, 1), (4, 1), (6, 1)),
        t_end=6.0,
        fit_window=(0.0, 3.0),
        max_relative_growth_rate_spread=20.0,
        max_relative_max_growth_spread=40.0,
    )
    assert mode_result.validation["passed"] is True
    assert mode_result.sweep_axis == "mode"
    assert set(mode_result.mode_x.tolist()) == {2, 4, 6}

    resistive_result = run_periodic_double_harris_parameter_sweep_validation(
        sweep_axis="resistivity",
        resistivities=(0.004, 0.005, 0.006),
        viscosity_values=(0.004, 0.005, 0.006),
        t_end=6.0,
        fit_window=(0.0, 3.0),
    )
    assert resistive_result.validation["passed"] is True
    assert resistive_result.sweep_axis == "resistivity"
    assert np.allclose(resistive_result.resistivity, resistive_result.viscosity)


@pytest.mark.slow
def test_periodic_double_harris_parameter_sweep_rejects_non_amplifying_mode_2_2() -> None:
    result = run_periodic_double_harris_parameter_sweep_validation(
        sweep_axis="mode",
        modes=((2, 1), (2, 2)),
        t_end=6.0,
        fit_window=(0.0, 3.0),
        max_relative_growth_rate_spread=20.0,
        max_relative_max_growth_spread=40.0,
    )
    assert result.validation["passed"] is False
    assert result.validation["checks"]["reconnected_flux_amplifies_all"] is False
    assert result.passed.tolist() == [True, False]
    assert result.reconnected_flux_amplification[1] == pytest.approx(1.0, abs=1.0e-3)


def test_periodic_double_harris_parameter_sweep_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="sweep_axis"):
        run_periodic_double_harris_parameter_sweep_validation(sweep_axis="bad")
    with pytest.raises(ValueError, match="shape"):
        run_periodic_double_harris_parameter_sweep_validation(shape=(6, 16))
    with pytest.raises(ValueError, match="modes"):
        run_periodic_double_harris_parameter_sweep_validation(modes=((1, 1),))
    with pytest.raises(ValueError, match="nonzero"):
        run_periodic_double_harris_parameter_sweep_validation(modes=((1, 1), (0, 0)))
    with pytest.raises(ValueError, match="unique"):
        run_periodic_double_harris_parameter_sweep_validation(modes=((1, 1), (1, 1)))
    with pytest.raises(ValueError, match="widths"):
        run_periodic_double_harris_parameter_sweep_validation(widths=(0.4,))
    with pytest.raises(ValueError, match="positive"):
        run_periodic_double_harris_parameter_sweep_validation(widths=(0.4, -0.5))
    with pytest.raises(ValueError, match="unique"):
        run_periodic_double_harris_parameter_sweep_validation(widths=(0.4, 0.4))
    with pytest.raises(ValueError, match="resistivities"):
        run_periodic_double_harris_parameter_sweep_validation(resistivities=(0.005,))
    with pytest.raises(ValueError, match="positive"):
        run_periodic_double_harris_parameter_sweep_validation(
            resistivities=(0.004, 0.0)
        )
    with pytest.raises(ValueError, match="unique"):
        run_periodic_double_harris_parameter_sweep_validation(
            resistivities=(0.004, 0.004)
        )
    with pytest.raises(ValueError, match="match resistivities length"):
        run_periodic_double_harris_parameter_sweep_validation(
            resistivities=(0.004, 0.005),
            viscosity_values=(0.004,),
        )
    with pytest.raises(ValueError, match="viscosity_values"):
        run_periodic_double_harris_parameter_sweep_validation(
            resistivities=(0.004, 0.005),
            viscosity_values=(0.004, 0.0),
        )
    with pytest.raises(ValueError, match="width"):
        run_periodic_double_harris_parameter_sweep_validation(width=0.0)
    with pytest.raises(ValueError, match="amplitude"):
        run_periodic_double_harris_parameter_sweep_validation(amplitude=0.0)
    with pytest.raises(ValueError, match="resistivity and viscosity"):
        run_periodic_double_harris_parameter_sweep_validation(resistivity=0.0)
    with pytest.raises(ValueError, match="perturbation_amplitude"):
        run_periodic_double_harris_parameter_sweep_validation(
            perturbation_amplitude=0.0
        )
    with pytest.raises(ValueError, match="perturbation_mode"):
        run_periodic_double_harris_parameter_sweep_validation(perturbation_mode=(0, 0))
    with pytest.raises(ValueError, match="dt"):
        run_periodic_double_harris_parameter_sweep_validation(dt=0.0)
    with pytest.raises(ValueError, match="t_end"):
        run_periodic_double_harris_parameter_sweep_validation(t_end=0.0)
    with pytest.raises(ValueError, match="save_interval"):
        run_periodic_double_harris_parameter_sweep_validation(save_interval=0.0)
    with pytest.raises(ValueError, match="must not exceed"):
        run_periodic_double_harris_parameter_sweep_validation(
            save_interval=7.0,
            t_end=6.0,
        )
    with pytest.raises(ValueError, match="at least two RK4"):
        run_periodic_double_harris_parameter_sweep_validation(
            t_end=0.01,
            dt=0.01,
            save_interval=0.005,
            fit_window=(0.0, 0.005),
        )
    with pytest.raises(ValueError, match="fit_window"):
        run_periodic_double_harris_parameter_sweep_validation(fit_window=(2.0, 1.0))
    with pytest.raises(ValueError, match="must not exceed"):
        run_periodic_double_harris_parameter_sweep_validation(fit_window=(0.0, 7.0))
    with pytest.raises(ValueError, match="at least three"):
        run_periodic_double_harris_parameter_sweep_validation(
            t_end=2.0,
            fit_window=(0.0, 1.0),
            save_interval=1.0,
        )
    with pytest.raises(ValueError, match="min_saved_samples"):
        run_periodic_double_harris_parameter_sweep_validation(min_saved_samples=2)
    with pytest.raises(ValueError, match="min_early_growth_rate"):
        run_periodic_double_harris_parameter_sweep_validation(min_early_growth_rate=0.0)
    with pytest.raises(ValueError, match="min_early_growth_factor"):
        run_periodic_double_harris_parameter_sweep_validation(min_early_growth_factor=1.0)
    with pytest.raises(ValueError, match="min_max_growth_factor"):
        run_periodic_double_harris_parameter_sweep_validation(min_max_growth_factor=1.0)
    with pytest.raises(ValueError, match="min_reconnected_flux_amplification"):
        run_periodic_double_harris_parameter_sweep_validation(
            min_reconnected_flux_amplification=1.0
        )
    with pytest.raises(ValueError, match="min_island_width_amplification"):
        run_periodic_double_harris_parameter_sweep_validation(
            min_island_width_amplification=1.0
        )
    with pytest.raises(ValueError, match="max_relative_energy_increase"):
        run_periodic_double_harris_parameter_sweep_validation(
            max_relative_energy_increase=-1.0
        )
    with pytest.raises(ValueError, match="max_relative_growth_rate_spread"):
        run_periodic_double_harris_parameter_sweep_validation(
            max_relative_growth_rate_spread=0.0
        )
    with pytest.raises(ValueError, match="max_relative_max_growth_spread"):
        run_periodic_double_harris_parameter_sweep_validation(
            max_relative_max_growth_spread=0.0
        )


def test_periodic_current_sheet_nonlinear_bridge_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        run_periodic_current_sheet_nonlinear_bridge_validation(shape=(3, 6))
    with pytest.raises(ValueError, match="dt"):
        run_periodic_current_sheet_nonlinear_bridge_validation(dt=0.0)
    with pytest.raises(ValueError, match="steps"):
        run_periodic_current_sheet_nonlinear_bridge_validation(steps=1)
    with pytest.raises(ValueError, match="save_every"):
        run_periodic_current_sheet_nonlinear_bridge_validation(save_every=0)
    with pytest.raises(ValueError, match="at least three"):
        run_periodic_current_sheet_nonlinear_bridge_validation(epsilons=(1.0e-2, 5.0e-3))
    with pytest.raises(ValueError, match="positive"):
        run_periodic_current_sheet_nonlinear_bridge_validation(
            epsilons=(1.0e-2, 0.0, 1.0e-3)
        )
    with pytest.raises(ValueError, match="strictly decreasing"):
        run_periodic_current_sheet_nonlinear_bridge_validation(
            epsilons=(1.0e-2, 2.0e-2, 1.0e-3)
        )
    with pytest.raises(ValueError, match="min_convergence_order"):
        run_periodic_current_sheet_nonlinear_bridge_validation(min_convergence_order=0.0)
    with pytest.raises(ValueError, match="max_finest_relative_error"):
        run_periodic_current_sheet_nonlinear_bridge_validation(max_finest_relative_error=0.0)


@pytest.mark.slow
def test_write_periodic_current_sheet_eigenvalue_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_current_sheet_eigenvalue_validation(
        tmp_path,
        shape=(6, 6),
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Dense tiny-grid")
    history = np.load(tmp_path / "periodic_current_sheet_eigenvalue.npz")
    assert history["schema"] == PERIODIC_CURRENT_SHEET_EIGENVALUE_SCHEMA
    assert history["matrix"].shape == (72, 72)
    assert history["eigenvalues_real"].shape == (72,)
    assert (
        tmp_path / "figures" / "periodic_current_sheet_spectrum.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-current-sheet"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "current-sheet-eigenvalue",
            "--outdir",
            str(outdir),
            "--nx",
            "6",
            "--ny",
            "6",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_double_harris_nonlinear_growth_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_double_harris_nonlinear_growth_validation(tmp_path)
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Nonlinear periodic")
    history = np.load(tmp_path / "periodic_double_harris_nonlinear_growth.npz")
    assert history["schema"] == PERIODIC_DOUBLE_HARRIS_NONLINEAR_GROWTH_SCHEMA
    assert history["time"].shape == history["perturbation_norm"].shape
    assert history["growth_factor"] > 2.0
    assert history["base_initial_psi"].shape == (48, 6)
    assert (
        tmp_path / "figures" / "periodic_double_harris_nonlinear_growth.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-double-harris"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "double-harris-growth",
            "--outdir",
            str(outdir),
            "--nx",
            "32",
            "--ny",
            "6",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_double_harris_seeded_long_run_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_double_harris_seeded_long_run_validation(
        tmp_path,
        shape=(16, 16),
        t_end=10.0,
        save_every=100,
        fit_window=(0.0, 6.0),
        min_max_growth_factor=1.2,
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Longer seeded")
    assert diagnostics["duration_label"] == "fast_validation"
    assert diagnostics["ci_fast_duration"] is False
    assert diagnostics["readme_release_media_grade"] is False
    assert diagnostics["t_end"] < diagnostics["documented_readme_media_min_t_end"]
    assert (
        validation["checks"]["short_duration_is_labeled_fast"] is True
    )
    history = np.load(tmp_path / "periodic_double_harris_seeded_long_run.npz")
    assert history["schema"] == PERIODIC_DOUBLE_HARRIS_SEEDED_LONG_RUN_SCHEMA
    assert history["time"].shape == history["perturbation_norm"].shape
    assert history["reconnected_flux"].shape == history["time"].shape
    assert history["seed_mode_reconnected_flux"].shape == history["time"].shape
    assert history["rutherford_island_width"].shape == history["time"].shape
    assert history["dominant_flux_mode_x"].shape == history["time"].shape
    assert history["dominant_flux_mode_y"].shape == history["time"].shape
    assert history["total_energy"].shape == history["time"].shape
    assert history["current_density_linf"].shape == history["time"].shape
    assert history["x_point_count"].shape == history["time"].shape
    assert history["o_point_count"].shape == history["time"].shape
    assert history["reconnected_flux_amplification"] > 1.0
    assert history["island_width_amplification"] > 1.0
    assert history["perturbed_psi"].shape[1:] == (16, 16)
    assert (
        tmp_path / "figures" / "periodic_double_harris_seeded_long_run.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-double-harris-long"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "double-harris-long-run",
            "--outdir",
            str(outdir),
            "--nx",
            "16",
            "--ny",
            "16",
            "--ci-fast",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()
    cli_diagnostics = json.loads((outdir / "diagnostics.json").read_text())
    assert cli_diagnostics["duration_label"] == "ci_fast"
    assert cli_diagnostics["ci_fast_duration"] is True
    assert cli_diagnostics["t_end"] == pytest.approx(10.0)


@pytest.mark.slow
def test_write_periodic_double_harris_seeded_long_run_movies(tmp_path) -> None:
    manifest_path, validation = write_periodic_double_harris_seeded_long_run_validation(
        tmp_path,
        shape=(16, 16),
        t_end=10.0,
        save_every=100,
        fit_window=(0.0, 6.0),
        min_max_growth_factor=1.2,
        movies=True,
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    assert (tmp_path / "figures" / "periodic_double_harris_flux.gif").stat().st_size > 0
    assert (
        tmp_path / "figures" / "periodic_double_harris_current.gif"
    ).stat().st_size > 0


@pytest.mark.slow
def test_write_periodic_double_harris_convergence_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_double_harris_convergence_validation(
        tmp_path,
        resolutions=(16, 18),
        dt_values=(0.02, 0.01),
        reference_resolution=16,
        t_end=6.0,
        fit_window=(0.0, 3.0),
        max_relative_growth_rate_spread=2.0,
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Tiny deterministic")
    history = np.load(tmp_path / "periodic_double_harris_convergence.npz")
    assert history["schema"] == PERIODIC_DOUBLE_HARRIS_CONVERGENCE_SCHEMA
    assert history["case_kind"].shape == (4,)
    assert history["resolution"].shape == history["dt"].shape
    assert history["fitted_early_growth_rate"].shape == history["dt"].shape
    assert history["reconnected_flux_amplification"].shape == history["dt"].shape
    assert history["island_width_amplification"].shape == history["dt"].shape
    manifest = json.loads(manifest_path.read_text())
    assert manifest["claim_level"] == "validation"
    assert manifest["outputs"]["artifact_manifest"] == "artifact_manifest.json"
    artifact_manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    artifact_paths = {record["path"] for record in artifact_manifest["files"]}
    assert {"manifest.json", "validation.json"}.issubset(artifact_paths)
    assert "production claims require" in manifest["claim_scope"]
    assert validation["diagnostics"]["resolution_growth_rate_spread"] <= validation[
        "thresholds"
    ]["max_relative_growth_rate_spread"]
    assert (
        tmp_path / "figures" / "periodic_double_harris_convergence.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-double-harris-convergence"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "double-harris-convergence",
            "--outdir",
            str(outdir),
            "--resolutions",
            "16,18",
            "--dt-values",
            "0.02,0.01",
            "--reference-resolution",
            "16",
            "--t-end",
            "6",
            "--fit-stop",
            "3",
            "--max-relative-growth-rate-spread",
            "2.0",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_double_harris_parameter_sweep_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_double_harris_parameter_sweep_validation(
        tmp_path,
        sweep_axis="width",
        widths=(0.35, 0.4, 0.45),
        t_end=6.0,
        fit_window=(0.0, 3.0),
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Deterministic seeded")
    history = np.load(tmp_path / "periodic_double_harris_parameter_sweep.npz")
    assert history["schema"] == PERIODIC_DOUBLE_HARRIS_PARAMETER_SWEEP_SCHEMA
    assert history["sweep_axis"] == "width"
    assert history["case_index"].shape == (3,)
    assert history["case_label"].shape == (3,)
    assert history["mode_x"].shape == history["mode_y"].shape
    assert history["width"].shape == history["resistivity"].shape
    assert history["fitted_early_growth_rate"].shape == history["case_index"].shape
    assert history["seed_mode_reconnected_flux_amplification"].shape == (
        history["case_index"].shape
    )
    assert history["max_x_point_count"].shape == history["case_index"].shape
    manifest = json.loads(manifest_path.read_text())
    assert manifest["claim_level"] == "validation"
    assert manifest["outputs"]["artifact_manifest"] == "artifact_manifest.json"
    artifact_manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    artifact_paths = {record["path"] for record in artifact_manifest["files"]}
    assert {"manifest.json", "validation.json"}.issubset(artifact_paths)
    assert "not a production" in manifest["claim_scope"]
    assert (
        tmp_path / "figures" / "periodic_double_harris_parameter_sweep.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-double-harris-parameter-sweep"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "double-harris-parameter-sweep",
            "--outdir",
            str(outdir),
            "--sweep-axis",
            "width",
            "--widths",
            "0.35,0.4,0.45",
            "--t-end",
            "6",
            "--fit-stop",
            "3",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_double_harris_promotion_report_and_cli(tmp_path) -> None:
    run_dir = tmp_path / "long-run"
    convergence_dir = tmp_path / "convergence"
    write_periodic_double_harris_seeded_long_run_validation(
        run_dir,
        shape=(16, 16),
        t_end=10.0,
        save_every=100,
        fit_window=(0.0, 6.0),
        min_max_growth_factor=1.2,
    )
    write_periodic_double_harris_convergence_validation(
        convergence_dir,
        resolutions=(16, 18),
        dt_values=(0.02, 0.01),
        reference_resolution=16,
        t_end=6.0,
        fit_window=(0.0, 3.0),
        max_relative_growth_rate_spread=2.0,
    )

    assessment = assess_periodic_double_harris_promotion(
        run_dir,
        convergence_dirs=(convergence_dir,),
        require_movies=False,
        min_history_samples=3,
        min_t_end=10.0,
    )
    assert assessment.diagnostics["schema"] == PERIODIC_DOUBLE_HARRIS_PROMOTION_SCHEMA
    assert assessment.validation["passed"] is True
    assert assessment.validation["checks"]["convergence_bundles_passed"] is True
    assert assessment.diagnostics["reconnected_flux_amplification"] > 1.0
    assert assessment.diagnostics["island_width_amplification"] > 1.0

    manifest_path, validation = write_periodic_double_harris_promotion_report(
        run_dir,
        convergence_dirs=(convergence_dir,),
        require_movies=False,
        min_history_samples=3,
        min_t_end=10.0,
    )
    assert manifest_path == run_dir / "promotion" / "manifest.json"
    assert validation["passed"] is True
    assert (run_dir / "promotion" / "promotion_readiness.json").exists()
    assert (run_dir / "promotion" / "figures" / "promotion_matrix.png").stat().st_size > 0
    readiness = json.loads((run_dir / "promotion" / "promotion_readiness.json").read_text())
    assert readiness["promotion_ready"] is True
    assert readiness["claim_level_if_passed"] == "validation"

    failing = assess_periodic_double_harris_promotion(
        run_dir,
        require_movies=False,
        min_history_samples=3,
        min_t_end=10.0,
        min_convergence_dirs=1,
    )
    assert failing.validation["passed"] is False
    assert failing.validation["checks"]["convergence_bundle_count"] is False

    outdir = tmp_path / "cli-promotion"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "double-harris-promotion-check",
            str(run_dir),
            "--outdir",
            str(outdir),
            "--convergence-dir",
            str(convergence_dir),
            "--no-require-movies",
            "--min-history-samples",
            "3",
            "--min-t-end",
            "10",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_current_sheet_timedomain_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_current_sheet_timedomain_validation(
        tmp_path,
        shape=(6, 6),
        t_end=2.5,
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Linear time-domain")
    history = np.load(tmp_path / "periodic_current_sheet_timedomain.npz")
    assert history["schema"] == PERIODIC_CURRENT_SHEET_TIMEDOMAIN_SCHEMA
    assert history["time"].shape == history["amplitude"].shape
    assert history["relative_decay_rate_error"] < 1.0e-8
    assert history["initial_psi"].shape == (6, 6)
    assert (
        tmp_path / "figures" / "periodic_current_sheet_timedomain.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-current-sheet-timedomain"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "current-sheet-timedomain",
            "--outdir",
            str(outdir),
            "--nx",
            "6",
            "--ny",
            "6",
            "--t-end",
            "2.5",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()


@pytest.mark.slow
def test_write_periodic_current_sheet_nonlinear_bridge_artifacts_and_cli(tmp_path) -> None:
    manifest_path, validation = write_periodic_current_sheet_nonlinear_bridge_validation(
        tmp_path,
        shape=(6, 6),
    )
    assert manifest_path == tmp_path / "manifest.json"
    assert validation["passed"] is True
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["references"]["scope"].startswith("Nonlinear reduced-MHD")
    history = np.load(tmp_path / "periodic_current_sheet_nonlinear_bridge.npz")
    assert history["schema"] == PERIODIC_CURRENT_SHEET_NONLINEAR_BRIDGE_SCHEMA
    assert history["epsilon"].shape == history["relative_error"].shape
    assert history["convergence_order"] > 1.8
    assert history["tangent_final_psi"].shape == (6, 6)
    assert (
        tmp_path / "figures" / "periodic_current_sheet_nonlinear_bridge.png"
    ).stat().st_size > 0

    outdir = tmp_path / "cli-current-sheet-nonlinear-bridge"
    cli_result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "current-sheet-nonlinear-bridge",
            "--outdir",
            str(outdir),
            "--nx",
            "6",
            "--ny",
            "6",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.stdout
    assert (outdir / "validation.json").exists()

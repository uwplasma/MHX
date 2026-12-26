from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from mhx.benchmarks import (
    DECAYING_MHD_TURBULENCE_SCHEMA,
    FORCED_TURBULENT_RECONNECTION_READINESS_SCHEMA,
    FORCED_TURBULENT_RECONNECTION_SCHEMA,
    assess_forced_turbulent_reconnection_readiness,
    run_decaying_mhd_turbulence_validation,
    run_forced_turbulent_reconnection_validation,
    write_decaying_mhd_turbulence_validation,
    write_forced_turbulent_reconnection_readiness_report,
    write_forced_turbulent_reconnection_validation,
)
from mhx.benchmarks.turbulence import (
    _high_k_fraction,
    _sample_indices,
    _sheet_fluxes,
    _write_scalar_movie,
)
from mhx.cli.main import app


def test_decaying_mhd_turbulence_validation_gate() -> None:
    result = run_decaying_mhd_turbulence_validation(
        shape=(16, 16),
        resistivity=2.0e-2,
        viscosity=2.0e-2,
        t_end=0.5,
        save_every=10,
    )

    assert result.schema == DECAYING_MHD_TURBULENCE_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.psi.shape == result.omega.shape == result.current_density.shape
    assert result.psi.shape[0] == result.time.size
    assert result.total_energy[-1] < result.total_energy[0]
    assert result.diagnostics["current_linf_growth"] > 0.0


def test_forced_turbulent_reconnection_validation_gate() -> None:
    result = run_forced_turbulent_reconnection_validation(
        shape=(16, 16),
        t_end=4.0,
        save_every=10,
        max_relative_energy_growth=10.0,
    )

    assert result.schema == FORCED_TURBULENT_RECONNECTION_SCHEMA
    assert result.validation["passed"] is True
    assert all(result.validation["checks"].values())
    assert result.reconnection_proxy is not None
    assert result.reconnection_rate_proxy is not None
    assert np.isfinite(result.reconnection_rate_proxy).all()
    changes = result.diagnostics["reconnection_proxy_change_by_sheet"]
    assert result.diagnostics["reconnection_proxy_change"] == min(changes.values()) > 0.0


@pytest.mark.slow
def test_turbulence_writers_and_cli(tmp_path) -> None:
    decay_manifest, decay_validation = write_decaying_mhd_turbulence_validation(
        tmp_path / "decay",
        shape=(16, 16),
        t_end=0.5,
        save_every=10,
        movies=True,
    )
    forced_manifest, forced_validation = write_forced_turbulent_reconnection_validation(
        tmp_path / "forced",
        shape=(16, 16),
        t_end=4.0,
        save_every=10,
        max_relative_energy_growth=10.0,
        movies=True,
    )

    assert decay_validation["passed"] is True
    assert forced_validation["passed"] is True
    assert json.loads((tmp_path / "decay" / "diagnostics.json").read_text())["schema"] == (
        DECAYING_MHD_TURBULENCE_SCHEMA
    )
    assert json.loads((tmp_path / "forced" / "diagnostics.json").read_text())["schema"] == (
        FORCED_TURBULENT_RECONNECTION_SCHEMA
    )
    for manifest in (decay_manifest, forced_manifest):
        payload = json.loads(manifest.read_text())
        assert payload["claim_level"] == "validation"
        assert (manifest.parent / payload["outputs"]["history"]).exists()
        assert (manifest.parent / payload["outputs"]["current_movie"]).exists()
        assert (manifest.parent / payload["outputs"]["flux_movie"]).exists()

    runner = CliRunner()
    cli_decay = runner.invoke(
        app,
        [
            "benchmark",
            "decaying-turbulence",
            "--outdir",
            str(tmp_path / "cli_decay"),
            "--nx",
            "16",
            "--ny",
            "16",
            "--t-end",
            "0.5",
        ],
    )
    assert cli_decay.exit_code == 0, cli_decay.stdout
    cli_forced = runner.invoke(
        app,
        [
            "benchmark",
            "forced-turbulent-reconnection",
            "--outdir",
            str(tmp_path / "cli_forced"),
            "--nx",
            "16",
            "--ny",
            "16",
            "--t-end",
            "4.0",
            "--save-every",
            "10",
            "--max-relative-energy-growth",
            "10.0",
        ],
    )
    assert cli_forced.exit_code == 0, cli_forced.stdout


def test_forced_turbulent_reconnection_readiness_report_and_cli(tmp_path) -> None:
    run_dir = tmp_path / "forced"
    write_forced_turbulent_reconnection_validation(
        run_dir,
        shape=(16, 16),
        t_end=4.0,
        save_every=10,
        max_relative_energy_growth=10.0,
        movies=True,
    )

    assessment = assess_forced_turbulent_reconnection_readiness(
        run_dir,
        require_movies=True,
        min_history_samples=5,
        min_t_end=1.0,
        max_relative_energy_growth=10.0,
    )
    assert assessment.promotion_ready is True
    assert assessment.diagnostics["schema"] == FORCED_TURBULENT_RECONNECTION_READINESS_SCHEMA
    assert assessment.validation["checks"]["reconnection_proxy_change_reached"] is True
    assert assessment.validation["checks"]["abs_reconnection_rate_reached"] is True

    manifest_path, validation = write_forced_turbulent_reconnection_readiness_report(
        run_dir,
        require_movies=True,
        min_history_samples=5,
        min_t_end=1.0,
        max_relative_energy_growth=10.0,
    )
    assert validation["passed"] is True
    assert manifest_path == run_dir / "readiness" / "manifest.json"
    assert (run_dir / "readiness" / "promotion_readiness.json").exists()
    assert (run_dir / "readiness" / "validation.json").exists()
    assert (run_dir / "readiness" / "figures" / "promotion_matrix.png").stat().st_size > 0
    artifact_manifest = json.loads((run_dir / "readiness" / "artifact_manifest.json").read_text())
    assert {record["path"] for record in artifact_manifest["files"]} >= {
        "manifest.json",
        "validation.json",
        "promotion_readiness.json",
        "figures/promotion_matrix.png",
    }

    runner = CliRunner()
    cli_ready = runner.invoke(
        app,
        [
            "benchmark",
            "forced-turbulent-reconnection-readiness-check",
            str(run_dir),
            "--require-movies",
            "--min-history-samples",
            "5",
            "--min-t-end",
            "1.0",
            "--max-relative-energy-growth",
            "10.0",
        ],
    )
    assert cli_ready.exit_code == 0, cli_ready.stdout

    cli_blocked = runner.invoke(
        app,
        [
            "benchmark",
            "forced-turbulent-reconnection-readiness-check",
            str(run_dir),
            "--min-history-samples",
            "999",
            "--min-t-end",
            "1.0",
            "--max-relative-energy-growth",
            "10.0",
        ],
    )
    assert cli_blocked.exit_code == 1
    assert "forced-turbulent-reconnection-readiness-check failed" in cli_blocked.output


def test_turbulence_rejects_invalid_inputs(tmp_path) -> None:
    with pytest.raises(ValueError, match="shape"):
        run_decaying_mhd_turbulence_validation(shape=(7, 8))
    with pytest.raises(ValueError, match="resistivity"):
        run_decaying_mhd_turbulence_validation(resistivity=0.0)
    with pytest.raises(ValueError, match="viscosity"):
        run_decaying_mhd_turbulence_validation(viscosity=0.0)
    with pytest.raises(ValueError, match="dt"):
        run_decaying_mhd_turbulence_validation(dt=0.0)
    with pytest.raises(ValueError, match="at least four"):
        run_decaying_mhd_turbulence_validation(t_end=0.01)
    with pytest.raises(ValueError, match="integer multiple"):
        run_decaying_mhd_turbulence_validation(t_end=0.501)
    with pytest.raises(ValueError, match="save_every"):
        run_decaying_mhd_turbulence_validation(save_every=0)
    with pytest.raises(ValueError, match="at least two"):
        run_decaying_mhd_turbulence_validation(t_end=0.04, save_every=100)
    with pytest.raises(ValueError, match="min_relative_energy_drop"):
        run_decaying_mhd_turbulence_validation(min_relative_energy_drop=-1.0)
    with pytest.raises(ValueError, match="max_relative_energy_growth"):
        run_decaying_mhd_turbulence_validation(max_relative_energy_growth=-1.0)
    with pytest.raises(ValueError, match="min_current_linf_growth"):
        run_decaying_mhd_turbulence_validation(min_current_linf_growth=-1.0)
    with pytest.raises(ValueError, match="max_magnetic_divergence_linf"):
        run_decaying_mhd_turbulence_validation(max_magnetic_divergence_linf=0.0)
    with pytest.raises(ValueError, match="width"):
        run_forced_turbulent_reconnection_validation(width=0.0)
    with pytest.raises(ValueError, match="perturbation_amplitude"):
        run_forced_turbulent_reconnection_validation(perturbation_amplitude=0.0)
    with pytest.raises(ValueError, match="turbulent amplitudes"):
        run_forced_turbulent_reconnection_validation(turbulent_flux_amplitude=-1.0)
    with pytest.raises(ValueError, match="forcing_amplitude"):
        run_forced_turbulent_reconnection_validation(forcing_amplitude=-1.0)
    with pytest.raises(ValueError, match="min_history_samples"):
        assess_forced_turbulent_reconnection_readiness(tmp_path, min_history_samples=0)
    with pytest.raises(ValueError, match="min_t_end"):
        assess_forced_turbulent_reconnection_readiness(tmp_path, min_t_end=0.0)
    with pytest.raises(ValueError, match="min_reconnection_proxy_change"):
        assess_forced_turbulent_reconnection_readiness(
            tmp_path,
            min_reconnection_proxy_change=-1.0,
        )
    with pytest.raises(ValueError, match="min_abs_reconnection_rate_proxy"):
        assess_forced_turbulent_reconnection_readiness(
            tmp_path,
            min_abs_reconnection_rate_proxy=-1.0,
        )
    with pytest.raises(ValueError, match="max_relative_energy_growth"):
        assess_forced_turbulent_reconnection_readiness(
            tmp_path,
            max_relative_energy_growth=-1.0,
        )


def test_turbulence_helper_branches(tmp_path) -> None:
    assert np.array_equal(_sample_indices(4, 10), np.arange(4))
    assert np.array_equal(_sample_indices(10, 4), np.array([0, 3, 6, 9]))
    assert _high_k_fraction(np.zeros((8, 8))) == 0.0
    assert _sheet_fluxes(np.zeros((8, 8))) == (0.0, 0.0)

    fields = np.linspace(0.0, 1.0, 3 * 8 * 8).reshape(3, 8, 8)
    movie_path = _write_scalar_movie(
        fields,
        tmp_path / "scalar.gif",
        cmap="viridis",
        symmetric=False,
        max_frames=2,
    )
    assert movie_path.stat().st_size > 0


@pytest.mark.parametrize("n", [16, 17, 32])
def test_sheet_fluxes_are_separate_and_ignore_extra_points(n) -> None:
    """One sheet has a large and a small island; the other sheet has none."""
    x = 2.0 * np.pi * np.arange(n)[:, None] / n - 0.05
    y = 2.0 * np.pi * np.arange(n)[None, :] / n - 0.03
    island = 0.1 * np.cos(y) + 0.06 * np.sin(2.0 * y) ** 2
    psi = np.cos(x) + island * (1.0 + np.cos(x)) / 2.0
    y_dense = np.linspace(0.0, 2.0 * np.pi, 100001)
    expected = np.ptp(0.1 * np.cos(y_dense) + 0.06 * np.sin(2.0 * y_dense) ** 2)
    for flux, other in (_sheet_fluxes(psi), _sheet_fluxes(-psi)[::-1]):
        assert abs(flux - expected) < 0.01 * expected
        assert other < 0.01 * expected


V1 = "mhx.validation.forced_turbulent_reconnection.v1"
RAMP = np.linspace(0.0, 0.01, 21)
FLAT = np.zeros(21)


@pytest.mark.parametrize(
    ("schema", "proxy", "rate", "supported", "changes", "rate_reached"),
    [
        (V1, RAMP, RAMP, True, True, True),
        (V1, RAMP, FLAT, True, True, False),
        (V1, FLAT, RAMP, True, False, True),
        (V1, FLAT, FLAT, True, False, False),
        (V1, np.stack([RAMP, RAMP], 1), np.stack([RAMP, RAMP], 1), False, False, False),
        (None, np.stack([RAMP, RAMP], 1), np.stack([FLAT, FLAT], 1), True, True, False),
        (None, np.stack([RAMP, RAMP], 1), np.full((21, 2), 1.0e-5), True, True, False),
        (None, np.full((21, 2), 1.0e-5), np.stack([RAMP, RAMP], 1), True, False, True),
        (None, np.stack([RAMP, FLAT], 1), np.stack([FLAT, RAMP], 1), True, False, False),
        (None, np.stack([RAMP, FLAT], 1), np.stack([RAMP, FLAT], 1), True, False, False),
        (None, np.stack([RAMP, RAMP], 1) - 1.0, np.stack([RAMP, RAMP], 1), True, False, True),
        (None, np.stack([RAMP, RAMP], 1) / 10.0, np.full((21, 2), 1.0e-4), True, True, True),
        (None, np.stack([RAMP] * 3, 1), np.stack([RAMP] * 3, 1), False, False, False),
        (None, RAMP, RAMP, False, False, False),
        (None, np.stack([RAMP, RAMP], 1)[:-1], np.stack([RAMP, RAMP], 1), False, False, False),
        (None, np.stack([RAMP, RAMP], 1), np.stack([RAMP, RAMP], 1)[:-1], False, False, False),
        ("unknown", np.stack([RAMP, RAMP], 1), np.stack([RAMP, RAMP], 1), False, True, True),
    ],
)
def test_readiness_checks_each_sheet_and_the_history_layout(
    tmp_path, schema, proxy, rate, supported, changes, rate_reached
) -> None:
    np.savez(
        tmp_path / "forced_turbulent_reconnection.npz",
        schema=schema or FORCED_TURBULENT_RECONNECTION_SCHEMA,
        time=np.arange(21.0),
        reconnection_proxy=proxy,
        reconnection_rate_proxy=rate,
    )
    (tmp_path / "validation.json").write_text('{"passed": true}')
    assessment = assess_forced_turbulent_reconnection_readiness(tmp_path)
    checks = assessment.validation["checks"]
    assert checks["execution_validation_passed"] is True
    assert checks["history_schema_supported"] is supported
    assert checks["reconnection_proxy_change_reached"] is changes
    assert checks["abs_reconnection_rate_reached"] is rate_reached
    assert assessment.diagnostics["legacy_history"] is (schema == V1)


@pytest.mark.parametrize(
    "time",
    [
        np.asarray(20.0),
        np.zeros(0),
        np.arange(21.0)[:, None],
        np.stack([np.arange(21.0)] * 2, 1),
        np.arange(21.0)[::-1],
        np.full(21, 20.0),
        np.where(np.arange(21) == 3, np.nan, np.arange(21.0)),
    ],
    ids=["scalar", "empty", "column", "two_columns", "reversed", "constant", "nan"],
)
@pytest.mark.parametrize("schema", [V1, FORCED_TURBULENT_RECONNECTION_SCHEMA])
def test_readiness_refuses_a_malformed_time_axis(tmp_path, schema, time) -> None:
    values = RAMP if schema == V1 else np.stack([RAMP, RAMP], 1)
    np.savez(
        tmp_path / "forced_turbulent_reconnection.npz",
        schema=schema,
        time=time,
        reconnection_proxy=values,
        reconnection_rate_proxy=values,
    )
    assessment = assess_forced_turbulent_reconnection_readiness(tmp_path)
    assert not assessment.promotion_ready
    assert not assessment.validation["checks"]["history_schema_supported"]

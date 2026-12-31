"""Unit tests for reusable plotting, diagnostic, and benchmark helpers extracted from examples."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mhx.benchmarks.current_sheet import (
    build_h_eta_field,
    decode_h_eta_params,
    gaussian_blob_state,
    h_truth_theta,
    simulate_field_eta_observables,
)
from mhx.benchmarks.kelvin_helmholtz import (
    CompressibleKelvinHelmholtzConfig,
    KelvinHelmholtzConfig,
    run_compressible_kelvin_helmholtz,
    uniform_compressible_mhd_state,
    write_kelvin_helmholtz_validation,
)
from mhx.benchmarks.orszag_tang import (
    modified_orszag_tang_initial_state,
    run_orszag_tang_parameter_scan,
)
from mhx.config import MeshConfig
from mhx.diagnostics import (
    SWEET_PARKER_HISTORY_KEYS,
    add_probe_noise,
    assess_sweet_parker_collapse,
    bilinear_sample_periodic,
    centring_shift,
    make_full_probe_grid,
    make_probe_grid,
    print_parameter_scan_table,
    print_sweet_parker_verdict,
)
from mhx.grids import CartesianGrid
from mhx.plotting import (
    plot_field_pair,
    plot_optimization_loss_curve,
    plot_parameter_scan,
    plot_probe_time_series,
    plot_sweet_parker_histories,
    plot_sweet_parker_snapshots,
    render_field_comparison_gif,
    render_side_by_side_vorticity_gif,
    write_sweet_parker_domain_gif,
)
from mhx.state import ReducedMHDParams

jax.config.update("jax_enable_x64", True)


def test_kelvin_helmholtz_reexport_and_validation(tmp_path: Path) -> None:
    shim_path = Path(__file__).parents[1] / "examples" / "kelvin_helmholtz.py"
    spec = importlib.util.spec_from_file_location("kh_example_shim", shim_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.CompressibleKelvinHelmholtzConfig is CompressibleKelvinHelmholtzConfig

    uniform = uniform_compressible_mhd_state(shape=(8, 8), density=1.2, pressure=2.0)
    assert uniform.density.shape == (8, 8)
    comp = run_compressible_kelvin_helmholtz(
        CompressibleKelvinHelmholtzConfig(shape=(8, 16), dt=5.0e-4, t_end=1.0e-3, save_every=1)
    )
    assert comp.final_state.density.shape == (8, 16)
    assert np.all(np.isfinite(np.asarray(comp.dye_entropy)))

    manifest, validation = write_kelvin_helmholtz_validation(
        tmp_path / "kh_val",
        primary_config=KelvinHelmholtzConfig(shape=(16, 32), dt=2.0e-3, t_end=0.02, save_every=5),
        comparison_config=KelvinHelmholtzConfig(shape=(8, 16), dt=2.0e-3, t_end=0.02, save_every=5),
        compressible_config=CompressibleKelvinHelmholtzConfig(
            shape=(8, 16), dt=5.0e-4, t_end=1.0e-3, save_every=1
        ),
        min_saved_samples=2,
        min_entropy_gain=0.0,
        max_resolution_entropy_rdiff=1.0,
        movies=True,
    )
    assert manifest.stat().st_size > 0
    assert (tmp_path / "kh_val" / "figures" / "kelvin_helmholtz_dye.gif").stat().st_size > 0
    assert validation["checks"]["finite_primary_histories"]


def test_probe_sampling_and_field_eta_ad_parity() -> None:
    grid = CartesianGrid.from_mesh_config(
        MeshConfig(shape=(16, 16), lower=(0.0, 0.0), upper=(2.0 * np.pi, 2.0 * np.pi))
    )
    center = (np.pi, np.pi)
    probes = make_probe_grid(center, grid, extent=1)
    assert probes.shape == (9, 2)
    full_probes = make_full_probe_grid(grid, n=4)
    assert full_probes.shape == (16, 2)

    mesh = grid.mesh()
    blob = gaussian_blob_state(grid, 0.5, 1.0, center)
    theta = h_truth_theta(2.0e-2, 0.5, 0.2, 0.6, 0.5, 0.2)
    decoded = decode_h_eta_params(theta, center, grid.lengths)
    assert decoded["A"] == pytest.approx(2.0e-2)

    def objective(amp: jnp.ndarray) -> jnp.ndarray:
        th = theta.at[0].set(amp)
        eta_f = build_h_eta_field(th, mesh, grid.lengths, center, 2.0e-2, 0.1)
        obs = simulate_field_eta_observables(
            eta_f, 1.0e-2, grid.lengths, 1.0e-2, 2, 1, probes, blob.psi, blob.omega
        )
        return jnp.sum(obs**2)

    grad_ad = float(jax.grad(objective)(jnp.asarray(2.0e-2)))
    eps = 1.0e-6
    plus = objective(jnp.asarray(2.0e-2 + eps))
    minus = objective(jnp.asarray(2.0e-2 - eps))
    grad_fd = float((plus - minus) / (2.0 * eps))
    assert grad_ad == pytest.approx(grad_fd, rel=1.0e-5)

    sample = bilinear_sample_periodic(blob.psi, probes, grid.lengths)
    assert sample.shape == (9,)
    noisy, clean, sigma = add_probe_noise(jnp.ones((3, 4, 3)) * jnp.arange(1, 4), 1.0e-2, 0)
    assert noisy.shape == clean.shape == (3, 4, 3)
    assert sigma.shape == (3,)


def test_sweet_parker_assessment_and_plotting_helpers(tmp_path: Path, capsys) -> None:
    assert centring_shift(float("nan"), 32, 0.1) == 0
    assert centring_shift(0.5, 32, 0.1) == 11

    t = np.linspace(0.0, 20.0, 41)
    h = {key: np.full_like(t, 1.0) for key in SWEET_PARKER_HISTORY_KEYS}
    h["current_x"] = np.where(t < 5.0, 1.0, 4.0)
    h["delta"] = np.where(t < 5.0, 0.2, 0.05)
    h["length"] = np.full_like(t, 1.0)
    h["length_current"] = np.full_like(t, 0.8)
    h["b_upstream"] = np.full_like(t, 1.0)
    h["v_inflow"] = np.full_like(t, 0.05)
    h["v_outflow"] = np.full_like(t, 0.8)
    h["reconnection_rate"] = np.full_like(t, 0.04)
    h["normalized_rate"] = np.full_like(t, 0.04)
    h["opening_angle_deg"] = np.full_like(t, 20.0)
    h["tilt_deg"] = np.zeros_like(t)
    h["sheet_x_point_count"] = np.ones_like(t)
    h["island_width"] = np.full_like(t, 0.2)
    h["delta_over_dx"] = np.full_like(t, 12.0)

    summary = assess_sweet_parker_collapse(
        t, h, resistivity=1.0e-3, viscosity=1.0e-3, sheet_separation=4.0
    )
    assert summary["checks"]["x_point_collapse"]
    assert summary["checks"]["steady_window_found"]
    print_sweet_parker_verdict(summary, tmp_path)
    assert "x_point_collapse" in capsys.readouterr().out

    hist_png = plot_sweet_parker_histories(t, h, summary, tmp_path / "histories.png")
    field = np.sin(np.linspace(0, 2 * np.pi, 16))[:, None] * np.ones((16, 16))
    snap_png = plot_sweet_parker_snapshots(
        [0.0, 1.0], [field, field], (4.0, 4.0), 1.0, tmp_path / "snaps.png", centred=True
    )
    gif_path = write_sweet_parker_domain_gif(
        [(0.0, field, field)], (4.0, 4.0), tmp_path / "dom.gif"
    )
    assert hist_png.stat().st_size > 0
    assert snap_png.stat().st_size > 0
    assert gif_path.stat().st_size > 0


def test_orszag_tang_and_shared_plotting_helpers(tmp_path: Path, capsys) -> None:
    grid = CartesianGrid.from_mesh_config(
        MeshConfig(shape=(8, 8), lower=(0.0, 0.0), upper=(4.0, 4.0))
    )
    theta = jnp.array([1.5, 0.8, 1.2, 0.5])
    target = modified_orszag_tang_initial_state(theta, grid)
    params = ReducedMHDParams(resistivity=1.0e-3, viscosity=1.0e-3)
    values, losses = run_orszag_tang_parameter_scan(
        0, 1.5, lambda th, _p: modified_orszag_tang_initial_state(th, grid),
        params, target, theta, num_points=3, relative_range=0.2,
    )
    assert losses[1] == pytest.approx(0.0, abs=1.0e-15)
    print_parameter_scan_table("p1", values, losses, 1.5)
    assert "Scan: p1 vs Loss" in capsys.readouterr().out

    scan_png = plot_parameter_scan("p1", values, losses, tmp_path)
    loss_png = plot_optimization_loss_curve(
        [(np.array([1.0, 0.2, 0.05]), "o-", "fit")], tmp_path / "loss.png", reference_level=0.1
    )
    probes = np.zeros((4, 6, 3))
    probes_png = plot_probe_time_series(
        np.arange(4.0), probes, probes, probes, [0, 1, 2, 3], tmp_path / "probes.png"
    )
    f2d = np.linspace(0.0, 1.0, 64).reshape(8, 8)
    pair_png = plot_field_pair(
        f2d, f2d, left_title="L", right_title="R", extent=(0.0, 1.0, 0.0, 1.0),
        path=tmp_path / "pair.png",
    )
    comp_gif = render_field_comparison_gif(
        [("a", np.stack([f2d, f2d])), ("b", np.stack([f2d, f2d]))],
        np.array([0.0, 1.0]), (1.0, 1.0), tmp_path / "comp.gif",
    )
    vort_gif = render_side_by_side_vorticity_gif(
        f2d, [f2d, f2d], 1.0, tmp_path / "vort.gif",
        left_title="Target", right_title_fn=lambda i, _n: f"Step {i + 1}",
    )
    for artifact in (scan_png, loss_png, probes_png, pair_png, comp_gif, vort_gif):
        assert artifact.stat().st_size > 0


def test_plot_field_pair_shares_common_norm_across_unequal_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    left = np.linspace(0.0, 1.0, 16).reshape(4, 4)
    right = np.linspace(0.0, 100.0, 16).reshape(4, 4)
    captured: list = []
    real_close = plt.close

    def capture_close(fig=None):
        if fig is not None:
            captured.append(fig)

    monkeypatch.setattr(plt, "close", capture_close)
    try:
        out = plot_field_pair(
            left,
            right,
            left_title="unit",
            right_title="scaled",
            extent=(0.0, 1.0, 0.0, 1.0),
            path=tmp_path / "unequal_pair.png",
        )
        assert out.stat().st_size > 0
        fig = captured[-1]
        img_left = fig.axes[0].images[0]
        img_right = fig.axes[1].images[0]
        assert img_left.norm.vmin == pytest.approx(0.0)
        assert img_left.norm.vmax == pytest.approx(100.0)
        assert img_right.norm.vmin == pytest.approx(0.0)
        assert img_right.norm.vmax == pytest.approx(100.0)
    finally:
        for fig in captured:
            real_close(fig)


@pytest.mark.parametrize(
    ("channel", "expected_label", "expected_suptitle"),
    [
        (0, "psi", "Magnetic-flux probe time series"),
        (1, "j_z", "Current-density probe time series"),
        (2, "eta * j", "Resistive-field probe time series"),
    ],
)
def test_plot_probe_time_series_labels_channels_accurately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    channel: int,
    expected_label: str,
    expected_suptitle: str,
) -> None:
    import matplotlib.pyplot as plt

    probes = np.zeros((4, 6, 3))
    captured: list = []
    real_close = plt.close

    def capture_close(fig=None):
        if fig is not None:
            captured.append(fig)

    monkeypatch.setattr(plt, "close", capture_close)
    try:
        out = plot_probe_time_series(
            np.arange(4.0),
            probes,
            probes,
            probes,
            [0, 1, 2, 3],
            tmp_path / f"probes_ch{channel}.png",
            channel=channel,
        )
        assert out.stat().st_size > 0
        fig = captured[-1]
        assert fig.axes[0].get_title() == f"{expected_label} at probe 0"
        assert fig.axes[0].get_ylabel() == expected_label
        assert fig._suptitle is not None
        assert fig._suptitle.get_text() == expected_suptitle
    finally:
        for fig in captured:
            real_close(fig)


def test_shifted_grid_probe_grid_and_periodic_sampler() -> None:
    grid = CartesianGrid.from_mesh_config(
        MeshConfig(shape=(4, 4), lower=(-1.0, -1.0), upper=(1.0, 1.0))
    )
    probes = make_full_probe_grid(grid, n=4)
    assert float(jnp.min(probes)) > -1.0
    assert float(jnp.max(probes)) < 1.0
    assert float(jnp.mean(probes[:, 0])) == pytest.approx(0.0, abs=1.0e-12)
    assert float(jnp.mean(probes[:, 1])) == pytest.approx(0.0, abs=1.0e-12)

    field = jnp.arange(16, dtype=jnp.float64).reshape(4, 4)
    sampled = bilinear_sample_periodic(
        field,
        jnp.asarray([[-0.75, -0.75]]),
        grid.lengths,
        lower=grid.lower,
    )
    assert float(sampled[0]) == pytest.approx(float(field[0, 0]))
    assert float(field[0, 0]) != float(field[2, 2])

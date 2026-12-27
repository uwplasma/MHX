"""The same-API contract: a 2D Simulation call becomes 3D by two fields."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
from mhx.equations import mhd3d
from mhx.simulation3d import resolved_initial_fields


def make_simulation(**overrides):
    settings = dict(
        shape=(8, 8, 8),
        equations="mhd3d",
        equilibrium=mhx.OrszagTang3DEquilibrium(),
        viscosity=5.0e-3,
        resistivity=5.0e-3,
        dt=1.0e-2,
        t_end=0.1,
        save_every=5,
        verbose=False,
    )
    settings.update(overrides)
    return mhx.Simulation(**settings)


def test_mhd3d_run_reports_plots_and_saves(tmp_path) -> None:
    result = make_simulation().run()

    assert result.trajectory.times.shape[0] == 2
    assert result.diagnostics["final_total_energy"] < result.diagnostics[
        "initial_total_energy"
    ]
    points = np.prod(result.config["shape"])
    scale = float(np.max(np.abs(np.asarray(result.final_state.b_hat)))) / points
    assert result.diagnostics["final_magnetic_divergence_linf"] < 1.0e-10 * scale

    figure = result.plot(tmp_path / "summary.png")
    assert figure.exists()
    data = result.save(tmp_path)
    payload = np.load(data)
    assert payload["dimension"] == 3
    assert payload["velocity"].shape == (2, 3, 8, 8, 8)


def test_mhd3d_default_integrator_upgrades_and_validates() -> None:
    assert make_simulation().integrator == "if_rk3"
    assert make_simulation(integrator="etdrk4").integrator == "etdrk4"
    with pytest.raises(ValueError, match="3D integrator"):
        make_simulation(integrator="backward_euler")


def test_mhd3d_shape_and_equilibrium_validation() -> None:
    with pytest.raises(ValueError, match="three grid sizes"):
        make_simulation(shape=(8, 8))
    with pytest.raises(TypeError, match="initial_fields"):
        mhx.Simulation(
            shape=(8, 8, 8),
            equations="mhd3d",
            dt=1.0e-2,
            t_end=0.1,
            verbose=False,
        ).run()


@pytest.mark.parametrize(
    ("shape", "device_count", "message"),
    [
        ((9, 8, 8), 2, "divide evenly"),
        ((8, 9, 8), 2, "divide evenly"),
        ((8, 8, 8), jax.device_count() + 1, "available"),
        ((8, 8, 8), 0, "at least 1"),
        ((8, 8, 8), -2, "at least 1"),
    ],
)
def test_mhd3d_rejects_an_unusable_device_count(shape, device_count, message) -> None:
    if shape != (8, 8, 8) and jax.device_count() < 2:
        pytest.skip("needs the multi-device conftest environment")
    with pytest.raises(ValueError, match=message):
        make_simulation(shape=shape, device_count=device_count).run()


def test_reduced_mhd_rejects_three_dimensional_shapes() -> None:
    with pytest.raises(ValueError, match="two grid sizes"):
        mhx.Simulation(shape=(8, 8, 8))


@pytest.mark.parametrize("integrator", ["if_rk3", "etdrk4"])
def test_mhd3d_raises_on_non_finite_fields(integrator) -> None:
    with (
        pytest.warns(RuntimeWarning, match="estimated stability limit"),
        pytest.raises(FloatingPointError, match="non-finite fields at step"),
    ):
        make_simulation(integrator=integrator, dt=1.0, t_end=40.0, save_every=5).run()


def test_mhd3d_unstable_step_runs_and_is_recorded() -> None:
    with pytest.warns(RuntimeWarning, match="UNSTABLE TIME STEP") as caught:
        result = make_simulation(dt=1.0, t_end=2.0).run()
    assert result.diagnostics["time_step_warning"] == str(caught[0].message)
    assert np.isfinite(result.diagnostics["final_total_energy"])
    assert "time_step_warning" not in make_simulation().run().diagnostics


def test_mhd3d_step_limit_uses_the_largest_kept_mode() -> None:
    shape = (12, 12, 12)
    simulation = make_simulation(shape=shape, dt=1.0, t_end=1.0)
    k = mhd3d.wavevectors(shape, (2.0 * np.pi,) * 3)
    mask = mhd3d.two_thirds_mask_rfft(shape)
    v, b = (
        np.asarray(mhd3d.to_physical(field, shape=shape))
        for field in resolved_initial_fields(simulation, k, mask, None)
    )
    speed = max(np.abs(v + b).sum(0).max(), np.abs(v - b).sum(0).max())
    limit = np.sqrt(3.0) / (float(jnp.abs(k * mask).max()) * speed)
    with pytest.warns(RuntimeWarning, match=f"estimated stability limit {limit:.3g} at"):
        simulation.run()


@pytest.mark.parametrize("equations", ["mhd3d", "compressible"])
def test_initial_fields_are_cut_at_the_dealiasing_mask(equations) -> None:
    result = make_simulation(
        equations=equations,
        equilibrium=mhx.ABCFlowEquilibrium(seed_amplitude=1.0),
        viscosity=0.0,
        resistivity=0.0,
    ).run()
    outside = ~np.asarray(mhd3d.two_thirds_mask_rfft(result.shape))

    assert np.max(np.abs(np.asarray(result.trajectory.states.b_hat[0]) * outside)) == 0.0


@pytest.mark.parametrize("equations", ["mhd3d", "compressible"])
def test_taylor_green_refuses_a_box_where_it_has_divergence(equations) -> None:
    long_box = dict(equations=equations, lower=(0.0,) * 3, upper=(2.0 * np.pi,) * 2 + (9.0,))
    with pytest.raises(ValueError, match="equal xyz sides"):
        make_simulation(equilibrium=mhx.TaylorGreenEquilibrium(), **long_box).run()
    tiny_unequal = dict(equations=equations, lower=(0.0,) * 3, upper=(1.0e-9, 2.0e-9, 1.0e-9))
    with pytest.raises(ValueError, match="equal xyz sides"):
        make_simulation(equilibrium=mhx.TaylorGreenEquilibrium(), **tiny_unequal).run()
    make_simulation(equilibrium=mhx.TaylorGreenAlternativeEquilibrium(), **long_box).run()


def test_taylor_green_traced_box_propagates_nan_when_sides_differ() -> None:
    shape = (8, 8, 8)
    mask = mhd3d.two_thirds_mask_rfft(shape)

    @jax.jit
    def init_fields(lx, ly, lz):
        lengths = (lx, ly, lz)
        sim = make_simulation(
            shape=shape,
            equilibrium=mhx.TaylorGreenEquilibrium(),
            lower=(0.0, 0.0, 0.0),
            upper=lengths,
        )
        k = mhd3d.wavevectors(shape, lengths)
        return resolved_initial_fields(sim, k, mask)

    v_ok, b_ok = init_fields(jnp.array(1.0e-9), jnp.array(1.0e-9), jnp.array(1.0e-9))
    assert jnp.all(jnp.isfinite(v_ok))
    assert jnp.all(jnp.isfinite(b_ok))

    v_bad, b_bad = init_fields(jnp.array(1.0e-9), jnp.array(2.0e-9), jnp.array(1.0e-9))
    assert jnp.all(jnp.isnan(v_bad))
    assert jnp.all(jnp.isnan(b_bad))


@pytest.mark.parametrize("equations", ["mhd3d", "compressible"])
def test_plot_uses_the_wavevectors_of_the_box(equations, tmp_path, monkeypatch) -> None:
    box = (4.0, 5.0, 6.0)
    result = make_simulation(equations=equations, lower=(0.0,) * 3, upper=box, t_end=0.01).run()
    used = []
    wavevectors = mhd3d.wavevectors

    def record(shape, lengths):
        used.append(lengths)
        return wavevectors(shape, lengths)

    monkeypatch.setattr(mhd3d, "wavevectors", record)
    result.plot(tmp_path / "summary.png")
    assert used == [box]

"""The same-API contract for ``equations="compressible"``."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import mhx


def make_simulation(**overrides):
    settings = dict(
        shape=(8, 8, 4),
        equations="compressible",
        equilibrium=mhx.OrszagTang3DEquilibrium(beta=0.8),
        sound_speed=4.0,
        viscosity=5.0e-3,
        bulk_viscosity=5.0e-3,
        resistivity=5.0e-3,
        dt=1.0e-3,
        t_end=0.05,
        save_every=10,
        verbose=False,
    )
    settings.update(overrides)
    return mhx.Simulation(**settings)


def test_compressible_run_reports_plots_and_saves(tmp_path, capsys) -> None:
    result = make_simulation().run()

    assert result.trajectory.times.shape[0] == 5
    assert result.diagnostics["final_density_relative_spread"] > 0.0
    points = np.prod(result.config["shape"])
    scale = float(np.max(np.abs(np.asarray(result.final_state.b_hat)))) / points
    assert result.diagnostics["final_magnetic_divergence_linf"] < 1.0e-10 * scale
    assert result.final_time == pytest.approx(0.05)

    result.print_summary()
    captured = capsys.readouterr().out
    assert "MHX compressible result" in captured
    assert "Density spread" in captured

    figure = result.plot(tmp_path / "summary.png")
    assert figure.exists()
    data = result.save(tmp_path)
    payload = np.load(data)
    assert payload["dimension"] == 3
    assert payload["density"].shape == (5, 8, 8, 4)
    assert payload["velocity"].shape == (5, 3, 8, 8, 4)
    # Log-density evolution keeps density positive by construction.
    assert float(payload["density"].min()) > 0.0


def test_compressible_validation_and_equilibrium_errors() -> None:
    with pytest.raises(ValueError, match="three grid sizes"):
        make_simulation(shape=(8, 8))
    with pytest.raises(TypeError, match="initial_fields"):
        mhx.Simulation(
            shape=(8, 8, 4),
            equations="compressible",
            dt=1.0e-3,
            t_end=0.01,
            verbose=False,
        ).run()
    with pytest.raises(ValueError, match="equations must be"):
        mhx.Simulation(shape=(8, 8), equations="unknown")


def test_compressible_sharded_simulation_matches_single_device(tmp_path) -> None:
    """The device_count path through compressible Simulation matches 1 device."""
    if jax.device_count() < 2:
        pytest.skip("needs the multi-device conftest environment")

    # Four steps saved every three, so the last compiled chunk is shorter.
    steps = dict(dt=2.0e-3, t_end=8.0e-3, save_every=3)
    single = make_simulation(**steps).run()
    sharded = make_simulation(**steps, device_count=2).run()
    assert sharded.device_count == 2
    assert sharded.trajectory.times.shape == (2,)
    assert sharded.save(tmp_path / "sharded.npz").exists()
    for field in ("lnrho_hat", "u_hat", "b_hat"):
        ref = np.asarray(getattr(single.final_state, field))
        got = np.asarray(getattr(sharded.final_state, field))
        scale = max(float(np.max(np.abs(ref))), 1.0)
        assert float(np.max(np.abs(got - ref))) < 1.0e-12 * scale

    with pytest.raises(ValueError, match="divide evenly"):
        make_simulation(shape=(9, 8, 4), device_count=2).run()
    with pytest.raises(ValueError, match="divide evenly"):
        make_simulation(shape=(8, 9, 4), device_count=2).run()
    with pytest.raises(ValueError, match="available"):
        make_simulation(shape=(8, 8, 4), device_count=jax.device_count() + 1).run()


def test_compressible_rejects_nonpositive_device_count() -> None:
    """device_count=0 and negative device_count raise ValueError instead of running."""
    for bad in (0, -2):
        with pytest.raises(ValueError, match="at least 1"):
            make_simulation(shape=(8, 8, 4), device_count=bad).run()


def test_hoisted_integrator_gradients_match_single_step_loop() -> None:
    """Hoisted evolve_etdrk4 and evolve_if_rk3 gradients match per-step loops."""
    import jax.numpy as jnp

    from mhx.state.mhd3d import MHD3DState
    from mhx.time_integrators.exponential import etdrk4_step, evolve_etdrk4
    from mhx.time_integrators.low_storage import evolve_if_rk3, if_rk3_step

    shape = (4, 4, 3)
    state0 = MHD3DState(
        v_hat=jnp.ones((3, *shape), dtype=jnp.complex128) * (0.2 + 0.1j),
        b_hat=jnp.ones((3, *shape), dtype=jnp.complex128) * (0.1 - 0.15j),
    )
    decay0 = MHD3DState(
        v_hat=jnp.linspace(0.05, 0.4, 3 * 4 * 4 * 3).reshape(3, *shape),
        b_hat=jnp.linspace(0.08, 0.5, 3 * 4 * 4 * 3).reshape(3, *shape),
    )
    dt = 0.05

    def nonlinear(state: MHD3DState) -> MHD3DState:
        return MHD3DState(
            v_hat=-0.1 * state.v_hat + 0.05 * state.b_hat,
            b_hat=0.04 * state.v_hat - 0.08 * state.b_hat,
        )

    for evolve_fn, step_fn in ((evolve_etdrk4, etdrk4_step), (evolve_if_rk3, if_rk3_step)):
        def loss_hoisted(
            st: MHD3DState, dec: MHD3DState, fn=evolve_fn
        ) -> jax.Array:
            traj = fn(st, nonlinear, dec, dt=dt, steps=6, save_every=2)
            final = jax.tree.map(lambda leaf: leaf[-1], traj.states)
            return jnp.real(jnp.sum(jnp.abs(final.v_hat) ** 2 + jnp.abs(final.b_hat) ** 2))

        def loss_unhoisted(
            st: MHD3DState, dec: MHD3DState, fn=step_fn
        ) -> jax.Array:
            cur = st
            for _ in range(6):
                cur = fn(cur, nonlinear, dec, dt)
            return jnp.real(jnp.sum(jnp.abs(cur.v_hat) ** 2 + jnp.abs(cur.b_hat) ** 2))

        g_hoisted = jax.grad(loss_hoisted, argnums=(0, 1))(state0, decay0)
        g_ref = jax.grad(loss_unhoisted, argnums=(0, 1))(state0, decay0)
        for got_leaf, ref_leaf in zip(
            jax.tree.leaves(g_hoisted), jax.tree.leaves(g_ref), strict=True
        ):
            np.testing.assert_allclose(
                np.asarray(got_leaf), np.asarray(ref_leaf), rtol=1e-13, atol=1e-13
            )

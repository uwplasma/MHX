"""The same-API contract: a 2D Simulation call becomes 3D by two fields."""

from __future__ import annotations

import numpy as np
import pytest

import mhx
from mhx.equations import mhd3d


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
    scale = float(np.max(np.abs(np.asarray(result.final_state.b_hat))))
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


def test_reduced_mhd_rejects_three_dimensional_shapes() -> None:
    with pytest.raises(ValueError, match="two grid sizes"):
        mhx.Simulation(shape=(8, 8, 8))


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
    make_simulation(equilibrium=mhx.TaylorGreenAlternativeEquilibrium(), **long_box).run()

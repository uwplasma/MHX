"""``Simulation.run`` differentiates in physical inputs and matches differences."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
from mhx._checks import nan_unless
from mhx.config import DiagnosticsConfig
from mhx.physics import (
    ElectronPressureTensorTerm,
    HyperResistivityTerm,
    ToyHallOhmTerm,
    VorticityDragTerm,
)
from mhx.physics.equilibria import OrszagTangEquilibrium

BASE = {
    "resistivity": 1.0e-2,
    "viscosity": 2.0e-2,
    "length": 6.0,
    "beta": 0.8,
    "eta4": 1.0e-4,
    "width": 0.7,
}


def _run(equations: str, name: str, value: jax.Array, **options):
    inputs = {**BASE, name: value}
    planar = equations == "reduced_mhd"
    if not planar:
        options["equilibrium"] = mhx.OrszagTang3DEquilibrium(beta=inputs["beta"])
    elif name == "width":
        options["equilibrium"] = mhx.PeriodicDoubleHarrisEquilibrium(width=value)
    else:
        options["equilibrium"] = OrszagTangEquilibrium()
    if name == "eta4":
        options["terms"] = (HyperResistivityTerm(eta4=value),)
    return mhx.Simulation(
        equations=equations,
        shape=(16, 16) if planar else (8, 8, 8),
        lower=(0.0,) * (2 if planar else 3),
        upper=(inputs["length"], 5.0) if planar else (inputs["length"], 5.0, 7.0),
        resistivity=inputs["resistivity"],
        viscosity=inputs["viscosity"],
        dt=1.0e-2,
        t_end=5.0e-2,
        save_every=2,
        **options,
    ).run()


def _loss(value: jax.Array, equations: str, name: str, options: dict) -> jax.Array:
    final = _run(equations, name, value, **options).final_state
    return sum(jnp.mean(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(final))


CASES = [
    *((model, name, {}) for model in ("reduced_mhd", "mhd3d", "compressible")
      for name in ("resistivity", "viscosity", "length")),
    ("reduced_mhd", "eta4", {}),
    ("reduced_mhd", "width", {}),
    ("mhd3d", "beta", {}),
    ("mhd3d", "resistivity", {"integrator": "etdrk4"}),
]


@pytest.mark.parametrize(("equations", "name", "options"), CASES)
def test_run_gradient_matches_differences(equations, name, options, capsys) -> None:
    value = BASE[name]
    step = 1.0e-4 * value

    def loss(x):
        return _loss(x, equations, name, options)

    gradient = jax.grad(loss)(value)
    compiled = jax.jit(jax.grad(loss))(value)
    assert capsys.readouterr().out == ""
    difference = float(loss(value + step) - loss(value - step)) / (2.0 * step)
    assert difference != 0.0
    assert float(gradient) == pytest.approx(difference, rel=1.0e-5)
    assert float(compiled) == pytest.approx(float(gradient), rel=1.0e-10)


@pytest.mark.parametrize("derivative", [jax.grad, jax.jacfwd])
def test_backward_euler_run_gradient_matches_differences(derivative) -> None:
    options = {"integrator": "backward_euler", "verbose": False}

    def loss(x):
        return _loss(x, "reduced_mhd", "resistivity", options)

    value, step = BASE["resistivity"], 1.0e-5
    difference = float(loss(value + step) - loss(value - step)) / (2.0 * step)
    assert float(derivative(loss)(value)) == pytest.approx(difference, rel=1.0e-4)


def test_fitted_growth_rate_differentiates_with_a_time_window() -> None:
    diagnostics = DiagnosticsConfig(
        quantities=("mode_growth",), mode=(1, 1), fit_time_window=(0.015, 0.045)
    )

    def growth(length):
        run = _run("reduced_mhd", "length", length, diagnostics=diagnostics, verbose=False)
        return run.diagnostics["gamma_fit"]

    difference = (growth(6.0 + 1.0e-4) - growth(6.0 - 1.0e-4)) / 2.0e-4
    assert float(jax.jit(jax.grad(growth))(6.0)) == pytest.approx(difference, rel=1.0e-5)


def test_traced_run_keeps_the_values_and_diagnostics_of_a_normal_run() -> None:
    def outputs(x):
        result = _run("reduced_mhd", "resistivity", x, verbose=False)
        return result.trajectory, result.diagnostics["final_total_energy"]

    normal, traced = outputs(BASE["resistivity"]), jax.jit(outputs)(BASE["resistivity"])
    for left, right in zip(jax.tree.leaves(normal), jax.tree.leaves(traced), strict=True):
        assert jnp.allclose(left, right, rtol=1.0e-12, atol=1.0e-14)


def _orszag_tang(**options):
    settings = {
        "shape": (8, 8),
        "equilibrium": OrszagTangEquilibrium(),
        "dt": 1.0e-2,
        "t_end": 2.0e-2,
        "save_every": 1,
        "verbose": False,
    }
    return mhx.Simulation(**{**settings, **options}).run()


def _orszag_tang_3d(resistivity, equations):
    # A step far above the wave limit diverges.
    return _orszag_tang(
        equations=equations,
        shape=(8, 8, 8),
        equilibrium=mhx.OrszagTang3DEquilibrium(beta=1.0e3),
        resistivity=resistivity,
        dt=1.0,
        t_end=20.0,
    )


def _harris(**parameters):
    return _orszag_tang(equilibrium=mhx.PeriodicDoubleHarrisEquilibrium(**parameters))


# A run as a function of one input, a value that a normal run rejects, and the error.
REJECTED = {
    "box": (lambda x: _orszag_tang(upper=(x, 5.0)), -6.0, ValueError),
    "width": (lambda x: _harris(width=x), -0.5, ValueError),
    "amplitude": (lambda x: _harris(amplitude=x), 0.0, ValueError),
    "mhd3d": (lambda x: _orszag_tang_3d(x, "mhd3d"), 1.0e-3, FloatingPointError),
    "compressible": (lambda x: _orszag_tang_3d(x, "compressible"), 1.0e-3, FloatingPointError),
}


def _energy_and_flags(run):
    def energy(value):
        result = run(value)
        final = sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(result.final_state))
        energy = result.diagnostics.get("final_total_energy", final)
        return energy, (result.valid, result.unstable_dt)

    return energy


@pytest.mark.filterwarnings("ignore:UNSTABLE TIME STEP:RuntimeWarning")
@pytest.mark.parametrize("name", REJECTED)
def test_traced_run_is_invalid_where_a_normal_run_raises(name) -> None:
    run, value, error = REJECTED[name]
    with pytest.raises(error):
        run(value)
    derivative = jax.value_and_grad(_energy_and_flags(run), has_aux=True)
    for function in (derivative, jax.jit(derivative)):
        (energy, (valid, _)), gradient = function(value)
        assert not valid
        assert jnp.isnan(energy)
        assert jnp.isnan(gradient)


@pytest.mark.parametrize("name", ["resistivity", "viscosity", "bulk_viscosity"])
def test_negative_dissipation_is_invalid(name) -> None:
    def run(value):
        if name == "bulk_viscosity":
            return _orszag_tang(
                equations="compressible",
                shape=(8, 8, 8),
                equilibrium=mhx.OrszagTang3DEquilibrium(),
                **{name: value},
            )
        return _orszag_tang(**{name: value})

    assert run(-1.0e-3).valid is False
    energy, (valid, _) = jax.jit(_energy_and_flags(run))(-1.0e-3)
    assert not valid
    assert jnp.isnan(energy)


@pytest.mark.parametrize(
    ("term", "name", "dissipative"),
    [
        (HyperResistivityTerm, "eta4", True),
        (HyperResistivityTerm, "nu4", True),
        (VorticityDragTerm, "rate", True),
        (ElectronPressureTensorTerm, "chi_x", True),
        (ElectronPressureTensorTerm, "chi_y", True),
        (ToyHallOhmTerm, "ion_skin_depth", False),
    ],
)
def test_negative_dissipation_of_a_term_is_invalid(term, name, dissipative) -> None:
    def run(value):
        return _orszag_tang(terms=(term(**{name: value}),))

    traced = jax.jit(_energy_and_flags(run))
    for value in (-1.0e-4, 0.0, 1.0e-4):
        expected = value >= 0.0 or not dissipative
        normal = run(value)
        assert normal.valid is expected
        assert np.isfinite(normal.diagnostics["final_total_energy"])
        energy, (valid, _) = traced(value)
        assert bool(valid) is expected
        assert bool(jnp.isfinite(energy)) is expected


def test_a_term_without_listed_coefficients_is_not_judged() -> None:
    @dataclass(frozen=True)
    class Growth:
        rate: float
        name = "growth"

        def rhs_addition(self, state, params, *, lengths):
            return jax.tree.map(lambda leaf: self.rate * leaf, state)

    class ListedGrowth(Growth):
        dissipation_coefficients = ("rate",)

    assert _orszag_tang(terms=(Growth(-1.0e-3),)).valid is True
    assert _orszag_tang(terms=(ListedGrowth(-1.0e-3),)).valid is False


def test_runs_without_a_stability_estimate_do_not_flag_the_time_step() -> None:
    """The same step triggers the warning of the explicit 2D scheme."""
    settings = {"resistivity": 10.0, "dt": 0.05, "t_end": 0.05}
    with pytest.warns(RuntimeWarning, match="UNSTABLE TIME STEP"):
        assert _orszag_tang(**settings).unstable_dt is True
    implicit = _orszag_tang(integrator="backward_euler", **settings)
    compressible = _orszag_tang(
        equations="compressible",
        shape=(8, 8, 8),
        equilibrium=mhx.OrszagTang3DEquilibrium(),
        **settings,
    )
    assert implicit.unstable_dt is False
    assert compressible.unstable_dt is False


def _resistive_run(resistivity):
    return _orszag_tang(resistivity=resistivity)


def test_unstable_time_step_is_flagged_and_stays_valid() -> None:
    """A normal run warns. A traced run has the same results and flags."""
    with pytest.warns(RuntimeWarning, match="UNSTABLE TIME STEP"):
        normal = _resistive_run(1.0e3)
    assert normal.valid is True
    assert normal.unstable_dt is True
    derivative = jax.jit(jax.value_and_grad(_energy_and_flags(_resistive_run), has_aux=True))
    (energy, (valid, unstable)), gradient = derivative(1.0e3)
    assert valid
    assert unstable
    assert float(energy) == pytest.approx(normal.diagnostics["final_total_energy"], rel=1.0e-12)
    assert jnp.isfinite(gradient)


@pytest.mark.filterwarnings("ignore:UNSTABLE TIME STEP:RuntimeWarning")
@pytest.mark.parametrize("equations", ["reduced_mhd", "mhd3d"])
@pytest.mark.parametrize("save_every", [2, 5])
def test_time_step_flag_is_the_same_in_a_traced_run(equations, save_every) -> None:
    planar = equations == "reduced_mhd"

    def flag(resistivity, dt):
        return _orszag_tang(
            equations=equations,
            shape=(8, 8) if planar else (8, 8, 8),
            equilibrium=OrszagTangEquilibrium() if planar else mhx.OrszagTang3DEquilibrium(),
            resistivity=resistivity,
            dt=dt,
            t_end=5.0 * dt,
            save_every=save_every,
        ).unstable_dt

    flags = []
    for dt in (0.01, 0.2, 0.3, 0.5) if planar else (0.01, 0.09, 0.1, 0.11):
        flags.append(flag(1.0e-2, dt))
        assert bool(jax.jit(flag, static_argnums=1)(1.0e-2, dt)) is flags[-1]
    assert flags[0] is False
    assert flags[-1] is True


def test_derivative_of_an_invalid_run_can_be_zero() -> None:
    """The initial energy depends on the resistivity only through ``valid``."""

    def initial_energy(resistivity):
        result = _resistive_run(resistivity)
        return result.diagnostics["initial_total_energy"], result.valid

    derivative = jax.jit(jax.value_and_grad(initial_energy, has_aux=True))
    (energy, valid), gradient = derivative(-1.0e-3)
    assert not valid
    assert jnp.isnan(energy)
    assert gradient == 0.0


def test_one_invalid_member_of_a_batch_leaves_the_others_unchanged() -> None:
    derivative = jax.value_and_grad(_energy_and_flags(_resistive_run), has_aux=True)
    batch = jnp.array([1.0e-2, -1.0e-2, 1.0e3])
    (energy, (valid, unstable)), gradient = jax.jit(jax.vmap(derivative))(batch)
    (expected, _), slope = jax.jit(derivative)(1.0e-2)
    assert valid.tolist() == [True, False, True]
    assert unstable.tolist() == [False, False, True]
    assert float(energy[0]) == pytest.approx(float(expected), rel=1.0e-14)
    assert float(gradient[0]) == pytest.approx(float(slope), rel=1.0e-12)
    assert jnp.isnan(energy).tolist() == [False, True, False]
    assert jnp.isnan(gradient).tolist() == [False, True, False]


@pytest.mark.parametrize("derivative", [jax.grad, jax.jacfwd])
def test_unconverged_backward_euler_is_invalid(derivative) -> None:
    def run(resistivity, dt=10.0):
        return _orszag_tang(
            integrator="backward_euler", resistivity=resistivity, dt=dt, t_end=2.0 * dt
        )

    with pytest.warns(RuntimeWarning, match="did not converge"):
        assert run(1.0e-3).valid is False
    assert run(1.0e-3, dt=1.0e-2).valid is True

    def outputs(value):
        result = run(value)
        energy = result.diagnostics["final_total_energy"]
        return energy, (energy, result.valid, result.diagnostics["implicit_converged"])

    slope, (energy, valid, converged) = jax.jit(derivative(outputs, has_aux=True))(1.0e-3)
    assert not valid
    assert not converged
    assert jnp.isnan(energy)
    assert jnp.isnan(slope)


def test_nan_unless_keeps_the_bits_of_valid_values() -> None:
    values = (jnp.array([-0.0, 1.0 / 3.0, 3.0e-308]), jnp.array([complex(-0.0, 0.1), 3.0 - 0.0j]))
    for before, after in zip(values, nan_unless(True, values), strict=True):
        assert np.asarray(before).tobytes() == np.asarray(after).tobytes()


def test_time_step_must_be_known() -> None:
    with pytest.raises(TypeError, match="mhx.time_integrators"):
        jax.grad(lambda dt: mhx.Simulation(dt=dt, t_end=0.1).dt)(1.0e-2)

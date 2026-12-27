"""``Simulation.run`` differentiates in physical inputs and matches differences."""

from __future__ import annotations

import re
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
from mhx.physics.equilibria import OrszagTangEquilibrium, ZeroEquilibrium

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


@pytest.mark.parametrize("equations", ["reduced_mhd", "mhd3d", "compressible"])
def test_bad_box_raises_or_makes_a_traced_run_invalid(equations) -> None:
    planar = equations == "reduced_mhd"

    def run(low, high, **options):
        return _orszag_tang(
            **options,
            equations=equations,
            shape=(8, 8) if planar else (8, 8, 8),
            equilibrium=OrszagTangEquilibrium() if planar else mhx.OrszagTang3DEquilibrium(),
            lower=(0.0, low) if planar else (0.0, low, 0.0),
            upper=(6.0, high) if planar else (6.0, high, 6.0),
        )

    def energy_and_flags(low, high):
        return _energy_and_flags(lambda bound: run(low, bound))(high)

    traced = jax.jit(jax.value_and_grad(energy_and_flags, argnums=1, has_aux=True))
    inf, nan = float("inf"), float("nan")
    bad = [(0.0, inf), (-inf, 6.0), (inf, inf), (0.0, nan), (nan, 6.0), (0.0, 0.0), (6.0, 0.0)]
    for low, high in [*bad, (-1.0e308, 1.0e308)]:
        with pytest.raises(ValueError, match="must be finite|must exceed lower"):
            run(low, high)
        (energy, (valid, _)), _ = traced(low, high)
        assert not valid
        assert jnp.isnan(energy)
    # One bound is known and the other traced.
    upper = jax.jit(lambda high: run(0.0, high).valid)
    lower = jax.jit(lambda low: run(low, 6.0).valid)
    assert [bool(upper(value)) for value in (6.0, 0.0, -1.0, inf, nan)] == [True] + [False] * 4
    assert [bool(lower(value)) for value in (0.0, 6.0, 7.0, -inf, nan)] == [True] + [False] * 4
    with pytest.raises(ValueError, match="must be finite"):
        jax.jit(lambda high: run(nan, high).valid)(6.0)
    # Both bounds are known arrays, and the run is inside a transformation.
    known = jnp.array(6.0), jnp.array(0.0)
    with pytest.raises(ValueError, match="must exceed lower"):
        jax.jit(lambda viscosity: run(*known, viscosity=viscosity).valid)(1.0e-3)
    assert jax.jit(lambda viscosity: run(*known[::-1], viscosity=viscosity).valid)(1.0e-3)
    assert run(0.0, 6.0).valid is True
    (energy, (valid, _)), gradient = traced(0.0, 6.0)
    assert valid
    assert jnp.isfinite(energy)
    assert jnp.isfinite(gradient)


def _run_in_box(equations, low, high, **options):
    planar = equations == "reduced_mhd"
    return _orszag_tang(
        equations=equations,
        shape=(8, 8) if planar else (8, 8, 8),
        equilibrium=OrszagTangEquilibrium() if planar else mhx.OrszagTang3DEquilibrium(),
        dt=1.0e-3,
        t_end=2.0e-3,
        lower=low[:2] if planar else low,
        upper=high[:2] if planar else high,
        **options,
    )


@pytest.mark.parametrize("equations", ["mhd3d", "compressible"])
def test_single_precision_bound_does_not_round_another_axis(equations) -> None:
    # Near 1e8 the spacing of float32 is 8, so the first length would round to zero.
    def run(high):
        return _run_in_box(equations, (1.0e8, high.dtype.type(0), 0.0), (1.0e8 + 4.0, high, 6.0))

    energies = []
    for dtype in (jnp.float32, jnp.float64):
        assert run(dtype(5)).valid is True
        energy, (valid, _) = jax.jit(_energy_and_flags(run))(dtype(5))
        assert valid
        energies.append(energy)
    np.testing.assert_allclose(energies[0], energies[1], rtol=1.0e-6)


@pytest.mark.parametrize("equations", ["reduced_mhd", "mhd3d", "compressible"])
def test_integer_length_that_wraps_is_invalid(equations) -> None:
    def run(high):
        kind = high.dtype.type
        low = 6 if kind == jnp.uint32 else -2_000_000_000
        return _run_in_box(equations, (kind(low), kind(0), kind(0)), (high, kind(5), kind(6)))

    traced = jax.jit(_energy_and_flags(run))
    # Reversed unsigned bounds give a large positive length.
    for bad in (2, 6):
        with pytest.raises(ValueError, match="must exceed lower"):
            run(jnp.uint32(bad))
        energy, (valid, _) = traced(jnp.uint32(bad))
        assert not valid
        assert jnp.isnan(energy)
    # Signed bounds in order, too far apart for their type, give a negative one.
    energy, (valid, _) = traced(jnp.int32(2_000_000_000))
    assert not valid
    assert jnp.isnan(energy)
    assert run(jnp.uint32(10)).valid is True
    energy, (valid, _) = traced(jnp.uint32(10))
    assert valid
    assert jnp.isfinite(energy)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("equations", ["reduced_mhd", "mhd3d", "compressible"])
def test_known_bounds_too_far_apart_for_their_type_raise(equations, monkeypatch) -> None:
    def run(low, high, viscosity=1.0e-3):
        return _run_in_box(equations, (low, 0.0, 0.0), (high, 6.0, 6.0), viscosity=viscosity)

    far = 2_000_000_000
    zero, six = np.int32(0), np.int32(6)
    good = (jnp.int32(-far), zero, zero), (jnp.int32(6 - far), six, six)
    assert _run_in_box(equations, *good).valid is True
    assert jax.jit(lambda viscosity: _run_in_box(equations, *good, viscosity=viscosity).valid)(0.1)

    def solve(*args, **options):
        raise AssertionError("the solver must not start")

    for module in ("simulation", "simulation3d", "simulation_compressible"):
        monkeypatch.setattr(f"mhx.{module}.run_chunks", solve)
    bad = [
        (jnp.int32(-far), jnp.int32(far), "not positive"),
        (np.int32(-far), np.int32(far), "not positive"),
        (-far, jnp.int32(far), "not positive"),  # The integer takes the type of the array.
        (jnp.float32(-3.0e38), jnp.float32(3.0e38), "must be finite"),
        (-1.0e308, 1.0e308, "must be finite"),
        (jnp.uint32(6), jnp.uint32(2), "must exceed lower"),
    ]
    for low, high, message in bad:
        with pytest.raises(ValueError, match=message):
            run(low, high)
        with pytest.raises(ValueError, match=message):
            jax.jit(lambda viscosity, low=low, high=high: run(low, high, viscosity).valid)(1.0e-3)


def _run_with_term(term, name):
    return lambda value: _orszag_tang(terms=(term(**{name: value}),))


def _run_3d(equations, name):
    return lambda value: _orszag_tang(
        equations=equations,
        shape=(8, 8, 8),
        equilibrium=mhx.OrszagTang3DEquilibrium(),
        **{name: value},
    )


# Every coefficient that must be finite and not negative.
DISSIPATION = {
    "resistivity": lambda x: _orszag_tang(resistivity=x),
    "viscosity": lambda x: _orszag_tang(viscosity=x),
    "3D resistivity": _run_3d("mhd3d", "resistivity"),
    "bulk_viscosity": _run_3d("compressible", "bulk_viscosity"),
    "HyperResistivityTerm.eta4": _run_with_term(HyperResistivityTerm, "eta4"),
    "HyperResistivityTerm.nu4": _run_with_term(HyperResistivityTerm, "nu4"),
    "VorticityDragTerm.rate": _run_with_term(VorticityDragTerm, "rate"),
    "ElectronPressureTensorTerm.chi_x": _run_with_term(ElectronPressureTensorTerm, "chi_x"),
    "ElectronPressureTensorTerm.chi_y": _run_with_term(ElectronPressureTensorTerm, "chi_y"),
}


@pytest.mark.parametrize("name", DISSIPATION)
def test_bad_dissipation_raises_or_invalidates_its_member_of_a_batch(name) -> None:
    run = DISSIPATION[name]
    message = re.escape(name.removeprefix("3D "))
    bad = {-1.0e-4: "non-negative", jnp.nan: "finite", jnp.inf: "finite", -jnp.inf: "finite"}
    for value, reason in bad.items():
        with pytest.raises(ValueError, match=f"{message} must be {reason}, got {value}"):
            run(value)
    assert run(0.0).valid is True

    derivative = jax.value_and_grad(_energy_and_flags(run), has_aux=True)
    alone = jax.jit(derivative)
    batch = jnp.array([0.0, *bad, 1.0e-4])
    good = [True, *(False for _ in bad), True]
    (energy, (valid, _)), gradient = jax.jit(jax.vmap(derivative))(batch)
    assert valid.tolist() == good
    assert jnp.isfinite(energy).tolist() == good
    for index, value in enumerate(batch):
        (expected, (alone_valid, _)), slope = alone(value)
        assert bool(alone_valid) is good[index]
        if good[index]:
            assert float(energy[index]) == pytest.approx(float(expected), rel=1.0e-13)
            assert float(gradient[index]) == pytest.approx(float(slope), rel=1.0e-9)
        else:
            assert jnp.isnan(expected)


def test_gradient_of_an_input_shared_by_a_batch_with_invalid_members() -> None:
    """The gradient is taken per member, and the invalid ones are dropped before the sum."""

    def energy(resistivity, viscosity):
        run = _orszag_tang(resistivity=resistivity, viscosity=viscosity)
        return run.diagnostics["final_total_energy"], run.valid

    derivative = jax.value_and_grad(energy, argnums=1, has_aux=True)
    batch = jnp.array([1.0e-2, -1.0e-2, jnp.nan, jnp.inf])
    (value, valid), gradient = jax.jit(jax.vmap(derivative, in_axes=(0, None)))(batch, 2.0e-2)
    (expected, _), slope = jax.jit(derivative)(1.0e-2, 2.0e-2)
    assert valid.tolist() == [True, False, False, False]
    assert float(slope) != 0.0
    total = jnp.where(valid, value, 0.0).sum()
    assert float(total) == pytest.approx(float(expected), rel=1.0e-13)
    total = jnp.where(valid, gradient, 0.0).sum()
    assert float(total) == pytest.approx(float(slope), rel=1.0e-9)


def test_known_bad_coefficient_raises_beside_a_traced_one() -> None:
    def energy(viscosity, resistivity):
        run = _orszag_tang(resistivity=resistivity, viscosity=viscosity)
        return run.diagnostics["final_total_energy"]

    assert jnp.isfinite(jax.grad(energy)(1.0e-2, 1.0e-2))
    for transform in (jax.jit, jax.grad):
        with pytest.raises(ValueError, match="resistivity must be non-negative, got -0.01"):
            transform(lambda x: energy(x, -1.0e-2))(1.0e-2)


def test_only_listed_coefficients_of_a_term_are_judged() -> None:
    @dataclass(frozen=True)
    class Growth:
        rate: float
        name = "growth"

        def rhs_addition(self, state, params, *, lengths):
            return jax.tree.map(lambda leaf: self.rate * leaf, state)

    class ListedGrowth(Growth):
        dissipation_coefficients = ("rate",)

    for run in (_run_with_term(Growth, "rate"), _run_with_term(ToyHallOhmTerm, "ion_skin_depth")):
        assert run(-1.0e-3).valid is True
        assert jax.jit(_energy_and_flags(run))(-1.0e-3)[1][0]
    listed = _run_with_term(ListedGrowth, "rate")
    with pytest.raises(ValueError, match="ListedGrowth.rate must be non-negative"):
        listed(-1.0e-3)
    assert not jax.jit(_energy_and_flags(listed))(-1.0e-3)[1][0]


@pytest.mark.parametrize(("window", "samples"), [((0.001, 0.002), 0), ((0.005, 0.012), 1)])
def test_missing_growth_rate_leaves_the_energy_and_its_gradient(window, samples) -> None:
    """The rate is None in a normal run and NaN in a traced one."""

    def diagnose(resistivity, quantity):
        settings = DiagnosticsConfig(quantities=(quantity,), mode=(1, 1), fit_time_window=window)
        return _orszag_tang(resistivity=resistivity, diagnostics=settings)

    def energy(resistivity, quantity):
        run = diagnose(resistivity, quantity)
        return run.diagnostics["final_total_energy"], (run.valid, run.diagnostics.get("gamma_fit"))

    normal = diagnose(1.0e-2, "mode_growth").diagnostics
    assert normal["gamma_fit"] is None
    assert normal["fit_sample_count"] == samples
    derivative = jax.jit(jax.value_and_grad(energy, has_aux=True), static_argnums=1)
    (value, (valid, rate)), gradient = derivative(1.0e-2, "mode_growth")
    assert valid
    assert jnp.isnan(rate)
    (plain, _), slope = derivative(1.0e-2, "energy")
    assert float(value) == pytest.approx(float(plain), rel=1.0e-14)
    assert float(gradient) == pytest.approx(float(slope), rel=1.0e-12)


def test_growth_rate_of_a_traced_run_is_that_of_a_normal_run() -> None:
    """A mode that stays zero has no rate: None in a normal run, NaN in a traced one."""

    def growth(resistivity, equilibrium):
        settings = DiagnosticsConfig(quantities=("mode_growth",), mode=(1, 1))
        run = _orszag_tang(resistivity=resistivity, equilibrium=equilibrium, diagnostics=settings)
        found = run.diagnostics
        return found["final_total_energy"], (
            run.valid, found["gamma_fit"], found["fit_sample_count"]
        )

    seeded = mhx.PeriodicDoubleHarrisEquilibrium(
        perturbation_amplitude=1.0e-2, perturbation_mode=(1, 1)
    )
    derivative = jax.jit(jax.value_and_grad(growth, has_aux=True), static_argnums=1)
    _, (_, rate, count) = growth(1.0e-2, seeded)
    (_, (valid, traced_rate, traced_count)), _ = derivative(1.0e-2, seeded)
    assert valid
    assert float(traced_rate) == pytest.approx(rate, rel=1.0e-9)
    assert float(traced_count) == count == 2.0

    _, (_, rate, count) = growth(1.0e-2, ZeroEquilibrium())
    assert rate is None
    assert count == 0.0
    (energy, (valid, rate, count)), gradient = derivative(1.0e-2, ZeroEquilibrium())
    assert valid
    assert jnp.isnan(rate)
    assert count == energy == gradient == 0.0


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

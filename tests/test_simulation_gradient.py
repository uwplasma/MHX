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


def _run(equations: str, inputs: dict, **options):
    values = {
        "resistivity": 1.0e-2, "viscosity": 2.0e-2, "length": 6.0, "beta": 0.8, "eta4": 1.0e-4
    } | inputs
    planar = equations == "reduced_mhd"
    if not planar:
        options["equilibrium"] = mhx.OrszagTang3DEquilibrium(beta=values["beta"])
    elif "width" in inputs:
        options["equilibrium"] = mhx.PeriodicDoubleHarrisEquilibrium(width=values["width"])
    else:
        options["equilibrium"] = OrszagTangEquilibrium()
    if "eta4" in inputs:
        options["terms"] = (HyperResistivityTerm(eta4=values["eta4"]),)
    return mhx.Simulation(
        equations=equations,
        shape=(16, 16) if planar else (8, 8, 8),
        lower=(0.0,) * (2 if planar else 3),
        upper=(values["length"], 5.0) if planar else (values["length"], 5.0, 7.0),
        resistivity=values["resistivity"],
        viscosity=values["viscosity"],
        dt=1.0e-2,
        t_end=5.0e-2,
        save_every=2,
        **options,
    ).run()


def _mean_square(state) -> jax.Array:
    return sum(jnp.mean(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(state))


COMMON = {"resistivity": 1.0e-2, "viscosity": 2.0e-2, "length": 6.0}
CASES = [
    ("reduced_mhd", {**COMMON, "eta4": 1.0e-4}, {}),
    ("reduced_mhd", {"width": 0.7}, {}),
    ("mhd3d", {**COMMON, "beta": 0.8}, {}),
    ("mhd3d", {"resistivity": 1.0e-2}, {"integrator": "etdrk4"}),
    ("compressible", COMMON, {}),
]


@pytest.mark.parametrize(("equations", "inputs", "options"), CASES)
def test_run_gradient_matches_differences(equations, inputs, options, capsys) -> None:
    """One compiled function gives the gradient, the differences and the values of a normal run."""

    def loss(values):
        run = _run(equations, values, **options)
        kept = run.trajectory, run.diagnostics.get("final_total_energy")
        return _mean_square(run.final_state), kept

    derivative = jax.value_and_grad(loss, has_aux=True)
    compiled = jax.jit(derivative)
    (_, traced), gradient = compiled(inputs)
    if "width" in inputs:  # Without jit the run takes the same branches, so one case is enough.
        _, eager = derivative(inputs)
        assert float(eager["width"]) == pytest.approx(float(gradient["width"]), rel=1.0e-10)
    assert capsys.readouterr().out == ""
    _, normal = loss(inputs)
    for left, right in zip(jax.tree.leaves(normal), jax.tree.leaves(traced), strict=True):
        np.testing.assert_allclose(right, left, rtol=1.0e-12, atol=1.0e-14)
    for name, value in inputs.items():
        step = 1.0e-4 * value
        high, low = (compiled({**inputs, name: value + s})[0][0] for s in (step, -step))
        difference = float(high - low) / (2.0 * step)
        assert difference != 0.0
        assert float(gradient[name]) == pytest.approx(difference, rel=1.0e-5)


def test_backward_euler_run_gradient_matches_differences() -> None:
    def loss(x):
        run = _run("reduced_mhd", {"resistivity": x}, integrator="backward_euler", verbose=False)
        value = _mean_square(run.final_state)
        return value, (value, run.valid)

    value, step = 1.0e-2, 1.0e-5
    compiled = jax.jit(jax.jacfwd(loss, has_aux=True))
    forward, (traced, _) = compiled(value)
    normal, (_, valid) = loss(value)
    assert valid is True
    assert float(traced) == pytest.approx(float(normal), rel=1.0e-12)
    high, low = (compiled(value + s)[1][0] for s in (step, -step))
    difference = float(high - low) / (2.0 * step)
    reverse, _ = jax.jit(jax.grad(loss, has_aux=True))(value)
    for slope in (forward, reverse):
        assert float(slope) == pytest.approx(difference, rel=1.0e-4)


def test_fitted_growth_rate_differentiates_with_a_time_window() -> None:
    diagnostics = DiagnosticsConfig(
        quantities=("mode_growth",), mode=(1, 1), fit_time_window=(0.015, 0.045)
    )

    @jax.jit
    @jax.value_and_grad
    def growth(length):
        run = _run("reduced_mhd", {"length": length}, diagnostics=diagnostics, verbose=False)
        return run.diagnostics["gamma_fit"]

    difference = (growth(6.0 + 1.0e-4)[0] - growth(6.0 - 1.0e-4)[0]) / 2.0e-4
    assert float(growth(6.0)[1]) == pytest.approx(float(difference), rel=1.0e-5)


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


def _energy_and_flags(run):
    def energy(*values):
        result = run(*values)
        final = sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(result.final_state))
        energy = result.diagnostics.get("final_total_energy", final)
        return energy, (result.valid, result.unstable_dt)

    return energy


def _harris(values):
    return _orszag_tang(equilibrium=mhx.PeriodicDoubleHarrisEquilibrium(**values))


# A run as a function of its inputs, inputs that a normal run rejects, and the error.
REJECTED = {
    "harris": (
        _harris,
        [{"width": -0.5, "amplitude": 1.0}, {"width": 0.5, "amplitude": 0.0}],
        ValueError,
    ),
    "mhd3d": (lambda x: _orszag_tang_3d(x, "mhd3d"), [1.0e-3], FloatingPointError),
    "compressible": (lambda x: _orszag_tang_3d(x, "compressible"), [1.0e-3], FloatingPointError),
}


@pytest.mark.filterwarnings("ignore:UNSTABLE TIME STEP:RuntimeWarning")
@pytest.mark.parametrize("name", REJECTED)
def test_traced_run_is_invalid_where_a_normal_run_raises(name) -> None:
    run, bad, error = REJECTED[name]
    derivative = jax.jit(jax.value_and_grad(_energy_and_flags(run), has_aux=True))
    for values in bad:
        with pytest.raises(error):
            run(values)
        (energy, (valid, _)), gradient = derivative(values)
        assert not valid
        assert jnp.isnan(energy)
        assert all(jnp.isnan(slope) for slope in jax.tree.leaves(gradient))


@pytest.mark.parametrize("equations", ["reduced_mhd", "mhd3d", "compressible"])
def test_bad_box_raises_or_makes_a_traced_run_invalid(equations) -> None:
    def run(low, high, first_low=0.0, first_high=6.0):
        return _run_in_box(equations, (first_low, low, 0.0), (first_high, high, 6.0))

    traced = jax.jit(jax.value_and_grad(_energy_and_flags(run), argnums=1, has_aux=True))
    inf, nan = float("inf"), float("nan")
    bad = [(0.0, inf), (-inf, 6.0), (inf, inf), (0.0, nan), (nan, 6.0), (0.0, 0.0), (6.0, 0.0)]
    for low, high in [*bad, (-1.0e308, 1.0e308)]:
        with pytest.raises(ValueError, match="must be finite|must exceed lower"):
            run(low, high)
        (energy, (valid, _)), _ = traced(low, high)
        assert not valid
        assert jnp.isnan(energy)
    (energy, (valid, _)), gradient = traced(0.0, 6.0)
    assert valid
    assert jnp.isfinite(energy)
    assert jnp.isfinite(gradient)
    (energy, (valid, _)), gradient = traced(0.0, -6.0)
    assert not valid
    assert jnp.isnan(energy)
    assert jnp.isnan(gradient)
    # One bound of an axis is known and the other traced.
    mixed = jax.jit(lambda low, high: run(0.0, high, low, 6.0).valid)
    assert [bool(mixed(0.0, high)) for high in (6.0, 0.0, -1.0, inf, nan)] == [True] + [False] * 4
    assert not any(mixed(low, 6.0) for low in (6.0, 7.0, -inf, nan))
    with pytest.raises(ValueError, match="must be finite"):
        jax.jit(lambda high: run(nan, high).valid)(6.0)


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

    assert run(jnp.float32(5)).valid is True
    traced = jax.jit(_energy_and_flags(run))
    (single, (valid, _)), (double, _) = traced(jnp.float32(5)), traced(jnp.float64(5))
    assert valid
    np.testing.assert_allclose(single, double, rtol=1.0e-6)


def test_integer_length_that_wraps_is_invalid() -> None:
    def run(high):
        kind = high.dtype.type
        low = 6 if kind == jnp.uint32 else -2_000_000_000
        return _run_in_box("mhd3d", (kind(low), kind(0), kind(0)), (high, kind(5), kind(6)))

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


# Every coefficient that must be finite and not negative.
TERMS = {
    HyperResistivityTerm: ("eta4", "nu4"),
    VorticityDragTerm: ("rate",),
    ElectronPressureTensorTerm: ("chi_x", "chi_y"),
}
DISSIPATION = {
    "reduced_mhd": [
        "resistivity",
        "viscosity",
        *(f"{term.__name__}.{name}" for term, names in TERMS.items() for name in names),
    ],
    "compressible": ["resistivity", "viscosity", "bulk_viscosity"],
}


@pytest.mark.parametrize("equations", DISSIPATION)
def test_bad_dissipation_raises_or_invalidates_its_member_of_a_batch(equations) -> None:
    def run(values):
        options = {name: value for name, value in values.items() if "." not in name}
        if equations == "reduced_mhd":
            options["terms"] = tuple(
                term(**{name: values[f"{term.__name__}.{name}"] for name in names})
                for term, names in TERMS.items()
            )
        return _run_in_box(equations, (0.0,) * 3, (6.0,) * 3, **options)

    zero = dict.fromkeys(DISSIPATION[equations], 0.0)
    assert run(zero).valid is True
    bad = {-1.0e-4: "non-negative", jnp.nan: "finite", jnp.inf: "finite", -jnp.inf: "finite"}
    members = [zero, dict.fromkeys(zero, 1.0e-4)]
    for name in zero:
        for value, reason in bad.items():
            members.append({**zero, name: value})
            message = f"{re.escape(name)} must be {reason}, got {value}"
            with pytest.raises(ValueError, match=message):
                run(members[-1])

    derivative = jax.value_and_grad(_energy_and_flags(run), has_aux=True)
    alone = jax.jit(derivative)
    batch = {name: jnp.array([member[name] for member in members]) for name in zero}
    (energy, (valid, _)), gradient = jax.jit(jax.vmap(derivative))(batch)
    good = [True, True] + [False] * (len(members) - 2)
    assert valid.tolist() == good
    assert jnp.isfinite(energy).tolist() == good
    for index, member in enumerate(members):
        (expected, (alone_valid, _)), slope = alone(member)
        assert bool(alone_valid) is good[index]
        if good[index]:
            assert float(energy[index]) == pytest.approx(float(expected), rel=1.0e-13)
            for name in zero:
                assert float(gradient[name][index]) == pytest.approx(float(slope[name]), rel=1.0e-9)
        else:
            assert jnp.isnan(expected)


@pytest.mark.filterwarnings("ignore:UNSTABLE TIME STEP:RuntimeWarning")
def test_invalid_members_of_a_batch_leave_the_others_unchanged() -> None:
    """The gradient of a shared input is taken per member, and the invalid ones are dropped."""

    def run(resistivity, viscosity):
        return _orszag_tang(resistivity=resistivity, viscosity=viscosity)

    derivative = jax.value_and_grad(_energy_and_flags(run), argnums=(0, 1), has_aux=True)
    batch = jnp.array([1.0e-2, -1.0e-2, jnp.nan, jnp.inf, 1.0e3])
    good = [True, False, False, False, True]
    (energy, (valid, unstable)), (own, shared) = jax.jit(jax.vmap(derivative, in_axes=(0, None)))(
        batch, 2.0e-2
    )
    alone = jax.jit(derivative)
    (expected, _), slopes = alone(1.0e-2, 2.0e-2)
    (last, _), last_slopes = alone(1.0e3, 2.0e-2)
    assert valid.tolist() == good
    assert unstable[jnp.array([0, 1, 4])].tolist() == [False, False, True]
    assert jnp.isfinite(energy).tolist() == good
    assert jnp.isnan(own).tolist() == [not member for member in good]
    assert float(energy[0]) == pytest.approx(float(expected), rel=1.0e-14)
    assert float(own[0]) == pytest.approx(float(slopes[0]), rel=1.0e-12)
    assert float(slopes[1]) != 0.0
    assert float(shared[0]) == pytest.approx(float(slopes[1]), rel=1.0e-9)
    total = jnp.where(valid, energy, 0.0).sum()
    assert float(total) == pytest.approx(float(expected + last), rel=1.0e-13)
    total = jnp.where(valid, shared, 0.0).sum()
    assert float(total) == pytest.approx(float(slopes[1] + last_slopes[1]), rel=1.0e-9)


def test_known_bad_coefficient_raises_beside_a_traced_one() -> None:
    def energy(viscosity):
        run = _orszag_tang(resistivity=-1.0e-2, viscosity=viscosity)
        return run.diagnostics["final_total_energy"]

    for transform in (jax.jit, jax.grad):
        with pytest.raises(ValueError, match="resistivity must be non-negative, got -0.01"):
            transform(energy)(1.0e-2)


def test_only_listed_coefficients_of_a_term_are_judged() -> None:
    @dataclass(frozen=True)
    class Growth:
        rate: float
        name = "growth"

        def rhs_addition(self, state, params, *, lengths):
            return jax.tree.map(lambda leaf: self.rate * leaf, state)

    class ListedGrowth(Growth):
        dissipation_coefficients = ("rate",)

    def unlisted(value):
        return _orszag_tang(terms=(Growth(value), ToyHallOhmTerm(ion_skin_depth=value)))

    def listed(value):
        return _orszag_tang(terms=(ListedGrowth(value),))

    assert unlisted(-1.0e-3).valid is True
    assert jax.jit(_energy_and_flags(unlisted))(-1.0e-3)[1][0]
    with pytest.raises(ValueError, match="ListedGrowth.rate must be non-negative"):
        listed(-1.0e-3)
    assert not jax.jit(_energy_and_flags(listed))(-1.0e-3)[1][0]


def test_missing_growth_rate_leaves_the_energy_and_its_gradient() -> None:
    """The rate is None in a normal run and NaN in a traced one."""

    def diagnose(resistivity, quantity, window):
        settings = DiagnosticsConfig(quantities=(quantity,), mode=(1, 1), fit_time_window=window)
        return _orszag_tang(resistivity=resistivity, diagnostics=settings)

    def energy(*inputs):
        run = diagnose(*inputs)
        return run.diagnostics["final_total_energy"], (run.valid, run.diagnostics.get("gamma_fit"))

    derivative = jax.jit(jax.value_and_grad(energy, has_aux=True), static_argnums=(1, 2))
    (plain, _), slope = derivative(1.0e-2, "energy", None)
    for window, samples in (((0.001, 0.002), 0), ((0.005, 0.012), 1)):
        normal = diagnose(1.0e-2, "mode_growth", window).diagnostics
        assert normal["gamma_fit"] is None
        assert normal["fit_sample_count"] == samples
        (value, (valid, rate)), gradient = derivative(1.0e-2, "mode_growth", window)
        assert valid
        assert jnp.isnan(rate)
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


def test_unstable_time_step_is_flagged_and_stays_valid() -> None:
    """A normal run warns. A traced run has the same results and flags."""

    def run(resistivity, **options):
        return _orszag_tang(resistivity=resistivity, dt=0.05, t_end=0.05, **options)

    with pytest.warns(RuntimeWarning, match="UNSTABLE TIME STEP"):
        normal = run(10.0)
    assert normal.valid is True
    assert normal.unstable_dt is True
    derivative = jax.jit(jax.value_and_grad(_energy_and_flags(run), has_aux=True))
    (energy, (valid, unstable)), gradient = derivative(10.0)
    assert valid
    assert unstable
    assert float(energy) == pytest.approx(normal.diagnostics["final_total_energy"], rel=1.0e-12)
    assert jnp.isfinite(gradient)
    # Runs without a stability estimate do not flag the same step.
    assert run(10.0, integrator="backward_euler").unstable_dt is False
    box = {"shape": (8, 8, 8), "equilibrium": mhx.OrszagTang3DEquilibrium()}
    assert run(10.0, equations="compressible", **box).unstable_dt is False


# Inputs on both sides of the limit. The length of 3.95 is flagged after the first two steps.
@pytest.mark.filterwarnings("ignore:UNSTABLE TIME STEP:RuntimeWarning")
@pytest.mark.parametrize(
    ("equations", "save_every", "stable", "unstable"),
    [
        ("reduced_mhd", 2, 8.0, 3.95),
        ("reduced_mhd", 5, 3.95, 3.0),
        ("mhd3d", 2, 0.8, 0.85),
        ("mhd3d", 5, 0.8, 0.85),
    ],
)
def test_time_step_flag_is_the_same_in_a_traced_run(
    equations, save_every, stable, unstable
) -> None:
    def flag(value):
        if equations == "reduced_mhd":
            options = {"upper": (value, 2.0 * jnp.pi), "viscosity": 1.0e-2, "dt": 0.3, "t_end": 1.5}
        else:
            equilibrium = mhx.OrszagTang3DEquilibrium(beta=value)
            options = {"shape": (8,) * 3, "equilibrium": equilibrium, "dt": 0.1, "t_end": 0.5}
        return _orszag_tang(
            equations=equations, resistivity=1.0e-2, save_every=save_every, **options
        ).unstable_dt

    traced = jax.jit(flag)
    for value, expected in ((stable, False), (unstable, True)):
        assert flag(value) is expected
        assert bool(traced(value)) is expected


def test_derivative_of_an_invalid_run_can_be_zero() -> None:
    """The initial energy depends on the resistivity only through ``valid``."""

    def initial_energy(resistivity):
        result = _orszag_tang(resistivity=resistivity)
        return result.diagnostics["initial_total_energy"], result.valid

    derivative = jax.jit(jax.value_and_grad(initial_energy, has_aux=True))
    (energy, valid), gradient = derivative(-1.0e-3)
    assert not valid
    assert jnp.isnan(energy)
    assert gradient == 0.0


def test_unconverged_backward_euler_is_invalid() -> None:
    def outputs(resistivity):
        result = _orszag_tang(
            integrator="backward_euler", resistivity=resistivity, dt=10.0, t_end=20.0
        )
        energy = result.diagnostics["final_total_energy"]
        return energy, (energy, result.valid, result.diagnostics["implicit_converged"])

    with pytest.warns(RuntimeWarning, match="did not converge"):
        assert outputs(1.0e-3)[1][1] is False
    for derivative in (jax.grad, jax.jacfwd):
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

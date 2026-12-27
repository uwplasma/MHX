"""The differentiable Harris tearing growth rate against converged and analytic rates."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from mhx.physics import harris_tearing_growth_rate

# Second-order differences on uniform grids of up to 1.2e6 points, extrapolated.
# (S, k, distance of the walls): rate
CONVERGED = {
    (250.0, 0.9, 10.0): 3.88219052e-3,
    (1.0e3, 0.5, 10.0): 1.31228697e-2,
    (1.0e3, 0.9, 10.0): 2.64373327e-3,
    (1.0e3, 0.05, 100.0): 1.12415333e-2,
    (1.0e4, 0.5, 10.0): 3.69699890e-3,
    (1.0e6, 0.5, 10.0): 2.48069332e-4,
    (1.0e6, 0.9, 10.0): 6.45199240e-5,
    (1.0e6, 0.05, 100.0): 6.18272491e-4,
    (1.0e8, 0.5, 10.0): 1.58030633e-5,
    (1.0e8, 0.05, 100.0): 4.78198501e-5,
}


@pytest.mark.parametrize(("lundquist", "wavenumber", "half_width"), CONVERGED)
def test_growth_rate_matches_converged_differences(lundquist, wavenumber, half_width) -> None:
    rate = harris_tearing_growth_rate(lundquist, wavenumber, half_width=half_width)
    expected = CONVERGED[lundquist, wavenumber, half_width]
    assert float(rate) == pytest.approx(expected, rel=1.0e-5)


def test_growth_rate_approaches_constant_psi_theory() -> None:
    """The coefficient and the exponent -3/5 of the constant-psi rate are recovered."""
    wavenumber = 0.5
    delta_prime = 2.0 * (1.0 / wavenumber - wavenumber)
    coefficient = (math.gamma(0.25) / (2.0 * math.pi * math.gamma(0.75))) ** 0.8

    def deviation(lundquist: float) -> float:
        theory = coefficient * wavenumber**0.4 * delta_prime**0.8 * lundquist**-0.6
        return theory / float(harris_tearing_growth_rate(lundquist, wavenumber)) - 1.0

    deviations = [deviation(10.0**p) for p in (4, 6, 8)]
    assert 0.0 < deviations[2] < 3.0e-3
    assert deviations[2] < deviations[1] < deviations[0]
    exponent = jax.grad(
        lambda p: jnp.log10(harris_tearing_growth_rate(10.0**p, wavenumber))
    )(8.0)
    assert float(exponent) == pytest.approx(-0.6, abs=2.0e-3)


@pytest.mark.parametrize("lundquist", [1.0e3, 1.0e6, 1.0e8])
def test_sheet_is_stable_above_the_threshold(lundquist) -> None:
    assert abs(float(harris_tearing_growth_rate(lundquist, 1.2))) < 1.0e-8


def test_wall_distance_gradient_matches_differences() -> None:
    def rate(half_width: float) -> jax.Array:
        return harris_tearing_growth_rate(1.0e3, 0.5, half_width=half_width)

    difference = float(rate(10.01) - rate(9.99)) / 0.02
    assert difference == pytest.approx(2.847e-6, rel=1.0e-3)
    assert float(jax.grad(rate)(10.0)) == pytest.approx(difference, rel=1.0e-4)


@pytest.mark.parametrize("position", range(4))
def test_growth_rate_refuses_inputs_that_are_not_positive(position) -> None:
    def rate(values: jax.Array) -> jax.Array:
        return harris_tearing_growth_rate(
            values[0], values[1], width=values[2], half_width=values[3]
        )

    values = jnp.asarray([1.0e3, 0.5, 1.0, 10.0]).at[position].multiply(-1.0)
    with pytest.raises(ValueError, match="positive"):
        rate(values)
    assert math.isnan(float(jax.jit(rate)(values)))


@pytest.mark.parametrize("kind", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_growth_rate_computes_in_float64_for_every_input_type(kind) -> None:
    """The wavenumber 0.5 and the width 1 are exact in every type."""
    expected = harris_tearing_growth_rate(1.0e8, 0.5)
    rate = harris_tearing_growth_rate(100_000_000, kind(0.5), width=kind(1), half_width=10)
    assert rate.dtype == jnp.float64
    assert float(rate) == float(expected)
    slope = jax.grad(lambda k: harris_tearing_growth_rate(1.0e8, k))
    assert slope(kind(0.5)).dtype == kind
    assert float(slope(kind(0.5))) == pytest.approx(
        float(slope(0.5)), rel=2.0 * float(jnp.finfo(kind).eps)
    )


def test_growth_rate_needs_enough_points_and_float64() -> None:
    with pytest.raises(ValueError, match="at least 16"):
        harris_tearing_growth_rate(1.0e3, 0.5, points=8)
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="float64"):
            harris_tearing_growth_rate(1.0e3, 0.5)
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("lundquist", [1.0e3, 1.0e6])
def test_growth_rate_gradient_matches_differences(lundquist) -> None:
    def rate(values: jax.Array) -> jax.Array:
        return harris_tearing_growth_rate(values[0], values[1], width=values[2])

    values = jnp.asarray([lundquist, 0.5, 1.0])
    gradient = jax.jit(jax.grad(rate))(values)
    for index in range(3):
        step = jnp.zeros(3).at[index].set(1.0e-4 * values[index])
        difference = (rate(values + step) - rate(values - step)) / (2.0 * step[index])
        assert float(gradient[index]) == pytest.approx(float(difference), rel=1.0e-5)


def test_growth_rate_scales_with_the_sheet_width() -> None:
    unit = harris_tearing_growth_rate(1.0e4, 0.5, half_width=10.0)
    wide = harris_tearing_growth_rate(5.0e3, 0.25, width=2.0, half_width=20.0)
    assert float(2.0 * wide) == pytest.approx(float(unit), rel=1.0e-6)


def test_growth_rate_maps_over_wavenumbers() -> None:
    wavenumbers = jnp.asarray([0.2, 0.5, 0.8])
    mapped = jax.vmap(lambda k: harris_tearing_growth_rate(1.0e4, k))(wavenumbers)
    single = jnp.stack([harris_tearing_growth_rate(1.0e4, k) for k in wavenumbers])
    assert float(jnp.max(jnp.abs(mapped / single - 1.0))) < 1.0e-8

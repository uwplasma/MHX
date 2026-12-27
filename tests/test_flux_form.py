"""The flux-form right-hand sides equal the bracket and rotational forms."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mhx.equations import mhd3d
from mhx.equations.reduced_mhd import (
    poisson_bracket,
    reduced_mhd_rhs_spectral,
    to_physical_state,
    to_spectral_state,
)
from mhx.numerics.spectral import inverse_laplacian, laplacian, parseval_weight, spectral_filter
from mhx.state import ReducedMHDParams, ReducedMHDState
from mhx.state.mhd3d import MHD3DParams, MHD3DState
from mhx.time_integrators import evolve_if_rk3, evolve_rk4

LENGTHS_2D = (2.0, 3.0)
LENGTHS_3D = (2.0, 3.0, 5.0)
IDEAL = ReducedMHDParams(resistivity=0.0, viscosity=0.0)


def _white_noise_2d(shape: tuple[int, int]) -> ReducedMHDState:
    psi, omega = jax.random.normal(jax.random.PRNGKey(1), (2, *shape))
    return ReducedMHDState(psi=psi, omega=omega)


def _white_noise_3d(shape: tuple[int, int, int], mask: jax.Array) -> tuple[MHD3DState, jax.Array]:
    k = mhd3d.wavevectors(shape, LENGTHS_3D)
    noise = jax.random.normal(jax.random.PRNGKey(2), (2, 3, *shape))
    v_hat, b_hat = (mhd3d.project(mhd3d.to_spectral(f) * mask, k) for f in noise)
    return MHD3DState(v_hat=v_hat, b_hat=b_hat), k


def _relative(left: jax.Array, right: jax.Array) -> float:
    return float(jnp.linalg.norm(left - right) / jnp.linalg.norm(right))


# 24, 27 and 48 are divisible by 3: |m| = n/3 is then a mode of the grid.
@pytest.mark.parametrize("shape", [(32, 32), (24, 24), (27, 48), (25, 32)])
def test_2d_flux_form_equals_the_filtered_brackets(shape) -> None:
    state = _white_noise_2d(shape)
    rhs = to_physical_state(
        reduced_mhd_rhs_spectral(
            to_spectral_state(state),
            IDEAL,
            lengths=LENGTHS_2D,
            dealiasing="two_thirds",
            ny=shape[1],
        ),
        ny=shape[1],
    )
    psi, omega = spectral_filter(state.psi), spectral_filter(state.omega)
    phi = inverse_laplacian(omega, lengths=LENGTHS_2D)
    current = laplacian(psi, lengths=LENGTHS_2D)

    def bracket(a: jax.Array, b: jax.Array) -> jax.Array:
        return spectral_filter(poisson_bracket(a, b, lengths=LENGTHS_2D))

    assert _relative(rhs.psi, -bracket(phi, psi)) < 1.0e-13
    assert _relative(rhs.omega, bracket(psi, current) - bracket(phi, omega)) < 1.0e-13


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 12, 12), (15, 18, 20)])
def test_3d_flux_form_equals_the_rotational_form(shape) -> None:
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state, k = _white_noise_3d(shape, mask)
    params = MHD3DParams(viscosity=0.0, resistivity=0.0, guide_field=(0.1, 0.2, 0.7))
    rhs = mhd3d.mhd3d_nonlinear(state, params, shape=shape, k=k, mask=mask)

    v, b, vorticity, current = (
        mhd3d.to_physical(f, shape=shape)
        for f in (
            state.v_hat,
            state.b_hat,
            mhd3d.curl_hat(state.v_hat, k),
            mhd3d.curl_hat(state.b_hat, k),
        )
    )
    b = b + jnp.asarray(params.guide_field)[:, None, None, None]
    force = jnp.cross(v, vorticity, axis=0) + jnp.cross(current, b, axis=0)
    electric = jnp.cross(v, b, axis=0)
    v_rhs = mhd3d.project(mhd3d.to_spectral(force) * mask, k)
    b_rhs = mhd3d.curl_hat(mhd3d.to_spectral(electric) * mask, k)
    assert _relative(rhs.v_hat, v_rhs) < 1.0e-13
    assert _relative(rhs.b_hat, b_rhs) < 1.0e-13


@pytest.mark.parametrize("points", [12, 15, 16, 18])
def test_3d_mask_removes_every_alias(points) -> None:
    kept = np.flatnonzero(np.asarray(mhd3d.two_thirds_mask_rfft((points,) * 3))[0, 0])
    highest = int(kept.max())
    assert points - 2 * highest > highest
    assert 3 * (highest + 1) >= points


@pytest.mark.parametrize("points", [24, 32])
def test_flux_forms_conserve_the_ideal_invariants(points) -> None:
    shape_2d = (points, points)
    weight = parseval_weight(shape_2d)
    state = to_spectral_state(
        ReducedMHDState(*(spectral_filter(f) for f in jax.tree.leaves(_white_noise_2d(shape_2d))))
    )
    rhs = reduced_mhd_rhs_spectral(
        state, IDEAL, lengths=LENGTHS_2D, dealiasing="two_thirds", ny=points
    )
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(points, 1.0 / points)[:, None] / LENGTHS_2D[0]
    ky = 2.0 * jnp.pi * jnp.arange(points // 2 + 1)[None, :] / LENGTHS_2D[1]
    k_squared = (kx**2 + ky**2).at[0, 0].set(1.0)

    def rate(left: jax.Array, right: jax.Array) -> float:
        product = weight * jnp.real(jnp.conj(left) * right)
        return float(jnp.sum(product) / jnp.sum(jnp.abs(product)))

    energy = weight * jnp.real(
        jnp.conj(state.omega) * rhs.omega / k_squared + jnp.conj(state.psi) * rhs.psi * k_squared
    )
    assert abs(float(jnp.sum(energy) / jnp.sum(jnp.abs(energy)))) < 1.0e-13
    assert abs(rate(state.psi, rhs.psi)) < 1.0e-13
    cross = weight * jnp.real(jnp.conj(state.omega) * rhs.psi + jnp.conj(state.psi) * rhs.omega)
    assert abs(float(jnp.sum(cross) / jnp.sum(jnp.abs(cross)))) < 1.0e-13

    shape = (points // 2,) * 3
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state3, k = _white_noise_3d(shape, mask.at[0, 0, 0].set(False))
    params = MHD3DParams(viscosity=0.0, resistivity=0.0)
    rhs3 = mhd3d.mhd3d_nonlinear(state3, params, shape=shape, k=k, mask=mask)
    weight = parseval_weight(shape)
    potential = mhd3d.curl_hat(state3.b_hat, k) / jnp.sum(k * k, axis=0).at[0, 0, 0].set(1.0)

    def balance(*pairs) -> float:
        products = jnp.stack([weight * jnp.real(jnp.conj(a) * b) for a, b in pairs])
        return abs(float(jnp.sum(products) / jnp.sum(jnp.abs(products))))

    assert balance((state3.v_hat, rhs3.v_hat), (state3.b_hat, rhs3.b_hat)) < 1.0e-13
    assert balance((state3.v_hat, rhs3.b_hat), (state3.b_hat, rhs3.v_hat)) < 1.0e-13
    assert balance((potential, rhs3.b_hat)) < 1.0e-13


def _transform_count(jaxpr) -> int:
    count = 0
    for equation in jaxpr.eqns:
        if equation.primitive.name == "fft":
            axes = len(equation.params["fft_lengths"])
            count += int(np.prod(equation.outvars[0].aval.shape[:-axes]))
        for inner in equation.params.values():
            if hasattr(inner, "jaxpr"):
                count += _transform_count(inner.jaxpr)
    return count


def test_transform_counts() -> None:
    state = to_spectral_state(_white_noise_2d((16, 16)))

    for dealiasing, expected in (("two_thirds", 7), ("none", 11)):
        jaxpr = jax.make_jaxpr(
            lambda s, rule=dealiasing: reduced_mhd_rhs_spectral(
                s, IDEAL, lengths=LENGTHS_2D, dealiasing=rule, ny=16
            )
        )(state)
        assert _transform_count(jaxpr.jaxpr) == expected

    shape = (8, 8, 8)
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state3, k = _white_noise_3d(shape, mask)
    params = MHD3DParams(viscosity=0.0, resistivity=0.0)
    jaxpr = jax.make_jaxpr(
        lambda s: mhd3d.mhd3d_nonlinear(s, params, shape=shape, k=k, mask=mask)
    )(state3)
    assert _transform_count(jaxpr.jaxpr) == 14


def test_gradient_through_the_flux_form_matches_differences() -> None:
    state = to_spectral_state(
        ReducedMHDState(*(spectral_filter(f) for f in jax.tree.leaves(_white_noise_2d((12, 12)))))
    )

    def final_flux(resistivity: jax.Array) -> jax.Array:
        params = ReducedMHDParams(resistivity=resistivity, viscosity=1.0e-2)
        final = evolve_rk4(
            state,
            lambda s: reduced_mhd_rhs_spectral(
                s, params, lengths=LENGTHS_2D, dealiasing="two_thirds", ny=12
            ),
            dt=1.0e-3,
            steps=20,
            save_every=20,
        ).states
        return jnp.sum(jnp.abs(final.psi) ** 2)

    shape = (12, 12, 12)
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state3, k = _white_noise_3d(shape, mask)

    def final_energy(resistivity: jax.Array) -> jax.Array:
        params = MHD3DParams(viscosity=1.0e-2, resistivity=resistivity)
        final = evolve_if_rk3(
            state3,
            lambda s: mhd3d.mhd3d_nonlinear(s, params, shape=shape, k=k, mask=mask),
            mhd3d.decay_rates(params, k),
            dt=1.0e-3,
            steps=10,
            save_every=10,
        ).states
        last = jax.tree.map(lambda leaf: leaf[-1], final)
        return mhd3d.energies(last, shape=shape)["total"]

    for function in (final_flux, final_energy):
        value, step = 1.0e-2, 1.0e-5
        difference = (function(value + step) - function(value - step)) / (2.0 * step)
        assert float(jax.grad(function)(value)) == pytest.approx(float(difference), rel=1.0e-7)


@pytest.mark.parametrize("dealiasing", ["two_thirds", "none"])
def test_box_gradient_is_the_same_alone_compiled_and_in_a_batch(dealiasing) -> None:
    state = to_spectral_state(
        ReducedMHDState(*(spectral_filter(f) for f in jax.tree.leaves(_white_noise_2d((12, 12)))))
    )
    params = ReducedMHDParams(resistivity=1.0e-2, viscosity=1.0e-2)

    def final_flux(lengths: jax.Array) -> jax.Array:
        final = evolve_rk4(
            state,
            lambda s: reduced_mhd_rhs_spectral(
                s, params, lengths=tuple(lengths), dealiasing=dealiasing, ny=12
            ),
            dt=1.0e-3,
            steps=10,
            save_every=10,
        ).states
        return jnp.sum(jnp.abs(final.psi) ** 2)

    boxes = jnp.array([[2.0, 3.0], [2.5, 3.0], [2.0, 4.0]])
    alone = jnp.stack([jax.grad(final_flux)(box) for box in boxes])
    step = 1.0e-5
    for axis in range(2):
        shift = step * jnp.eye(2)[axis]
        difference = (final_flux(boxes[0] + shift) - final_flux(boxes[0] - shift)) / (2.0 * step)
        assert float(alone[0, axis]) == pytest.approx(float(difference), rel=1.0e-6)
    compiled = jnp.stack([jax.jit(jax.grad(final_flux))(box) for box in boxes])
    batched = jax.jit(jax.vmap(jax.grad(final_flux)))(boxes)
    np.testing.assert_allclose(compiled, alone, rtol=1.0e-10)
    np.testing.assert_allclose(batched, alone, rtol=1.0e-10)


def test_3d_reverse_pass_keeps_each_field_component_once() -> None:
    shape = (8, 8, 8)
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state, k = _white_noise_3d(shape, mask)
    params = MHD3DParams(viscosity=0.0, resistivity=0.0)
    _, pullback = jax.vjp(
        lambda s: mhd3d.mhd3d_nonlinear(s, params, shape=shape, k=k, mask=mask), state
    )
    kept = sum(leaf.size for leaf in jax.tree.leaves(pullback) if leaf.shape[-3:] == shape)
    assert kept == 6 * 8**3

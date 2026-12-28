"""The flux-form right-hand sides equal the bracket and rotational forms."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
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
from mhx.time_integrators import evolve_etdrk4, evolve_if_rk3, evolve_rk4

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


def _rotational_rhs(state: MHD3DState, guide_field, *, shape, k, mask) -> MHD3DState:
    """``v x omega + j x B`` and ``curl(v x B)``, from products of filtered fields."""
    v, b, vorticity, current = (
        mhd3d.to_physical(field * mask, shape=shape)
        for field in (
            state.v_hat,
            state.b_hat,
            mhd3d.curl_hat(state.v_hat, k),
            mhd3d.curl_hat(state.b_hat, k),
        )
    )
    b = b + jnp.asarray(guide_field)[:, None, None, None]
    force = jnp.cross(v, vorticity, axis=0) + jnp.cross(current, b, axis=0)
    electric = jnp.cross(v, b, axis=0)
    return MHD3DState(
        v_hat=mhd3d.project(mhd3d.to_spectral(force) * mask, k),
        b_hat=mhd3d.curl_hat(mhd3d.to_spectral(electric) * mask, k),
    )


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 12, 12), (15, 18, 20)])
def test_3d_flux_form_equals_the_rotational_form(shape) -> None:
    mask = mhd3d.two_thirds_mask_rfft(shape)
    state, k = _white_noise_3d(shape, mask)
    params = MHD3DParams(viscosity=0.0, resistivity=0.0, guide_field=(0.1, 0.2, 0.7))
    rhs = mhd3d.mhd3d_nonlinear(state, params, shape=shape, k=k, mask=mask)
    expected = _rotational_rhs(state, params.guide_field, shape=shape, k=k, mask=mask)
    assert _relative(rhs.v_hat, expected.v_hat) < 1.0e-13
    assert _relative(rhs.b_hat, expected.b_hat) < 1.0e-13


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


FORCED_SHAPE = (12, 12, 12)
FORCED_BOX = {
    "equations": "mhd3d",
    "shape": FORCED_SHAPE,
    "upper": LENGTHS_3D,
    "lower": (0.0, 0.0, 0.0),
    "equilibrium": mhx.OrszagTang3DEquilibrium(),
    "viscosity": 1.0e-2,
    "resistivity": 2.0e-2,
    "guide_field": (0.1, 0.2, 0.7),
    "dt": 1.0e-2,
    "t_end": 0.1,
    "save_every": 10,
    "verbose": False,
}


def _force(kind: str) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return a force on one field, ``k`` and the filter."""
    k = mhd3d.wavevectors(FORCED_SHAPE, LENGTHS_3D)
    mask = mhd3d.two_thirds_mask_rfft(FORCED_SHAPE)
    noise = mhd3d.to_spectral(jax.random.normal(jax.random.PRNGKey(3), (3, *FORCED_SHAPE)))
    transverse = mhd3d.project(noise, k)
    force = {
        "raw": noise,
        "longitudinal": (noise - transverse) * mask,
        "above the filter": transverse * ~mask,
        "retained": transverse * mask,
    }[kind]
    return force, k, mask


def _forced_run(field: str, force, **options) -> mhx.simulation3d.MHD3DResult:
    leaves = {"v_hat": 0.0, "b_hat": 0.0, field: force}
    return mhx.Simulation(**{**FORCED_BOX, **options}, forcing=MHD3DState(**leaves)).run()


@pytest.mark.parametrize("field", ["v_hat", "b_hat"])
@pytest.mark.parametrize("kind", ["longitudinal", "above the filter"])
def test_forcing_that_the_model_cannot_hold_has_no_effect(field, kind) -> None:
    force, _, _ = _force(kind)
    assert float(jnp.max(jnp.abs(force))) > 1.0
    forced = _forced_run(field, force).final_state
    free = _forced_run(field, jnp.zeros_like(force)).final_state
    assert _relative(forced.v_hat, free.v_hat) < 1.0e-13
    assert _relative(forced.b_hat, free.b_hat) < 1.0e-13


@pytest.mark.parametrize("field", ["v_hat", "b_hat"])
@pytest.mark.parametrize("kind", ["retained", "raw"])
@pytest.mark.parametrize("integrator", ["if_rk3", "etdrk4"])
def test_forced_run_equals_the_rotational_form(field, kind, integrator) -> None:
    force, k, mask = _force(kind)
    result = _forced_run(field, force, integrator=integrator)
    kept = mhd3d.project(force, k) * mask
    params = MHD3DParams(viscosity=1.0e-2, resistivity=2.0e-2)

    def rhs(state: MHD3DState) -> MHD3DState:
        rates = _rotational_rhs(
            state, FORCED_BOX["guide_field"], shape=FORCED_SHAPE, k=k, mask=mask
        )
        return rates._replace(**{field: getattr(rates, field) + kept})

    initial = MHD3DState(
        *(
            mhd3d.project(mhd3d.to_spectral(values), k) * mask
            for values in FORCED_BOX["equilibrium"].initial_fields(FORCED_SHAPE)
        )
    )
    evolve = {"if_rk3": evolve_if_rk3, "etdrk4": evolve_etdrk4}[integrator]
    states = evolve(
        initial, rhs, mhd3d.decay_rates(params, k), dt=1.0e-2, steps=10, save_every=10
    ).states
    for name in ("v_hat", "b_hat"):
        final = getattr(result.final_state, name)
        assert _relative(final, getattr(states, name)[-1]) < 1.0e-12
        divergence = mhd3d.divergence_linf(final, k, shape=FORCED_SHAPE)
        assert float(divergence) < 1.0e-13
    free = _forced_run(field, 0.0, integrator=integrator).final_state
    assert _relative(getattr(result.final_state, field), getattr(free, field)) > 1.0e-3


def test_forcing_leaves_may_be_scalars_but_not_none() -> None:
    force, _, _ = _force("raw")
    scalar = _forced_run("v_hat", force).final_state
    full = mhx.Simulation(
        **FORCED_BOX, forcing=MHD3DState(v_hat=np.asarray(force), b_hat=jnp.zeros_like(force))
    ).run()
    np.testing.assert_array_equal(scalar.v_hat, full.final_state.v_hat)
    with pytest.raises(TypeError):
        _forced_run("v_hat", None)


def test_forced_run_is_the_same_on_a_device_mesh() -> None:
    if jax.device_count() < 4:
        pytest.skip("needs the four-device conftest environment")
    force = jax.device_put(_force("raw")[0], jax.devices()[0])
    single, sharded = (
        jax.tree.map(np.asarray, _forced_run("b_hat", force, device_count=count).final_state)
        for count in (1, 4)
    )
    assert _relative(sharded.v_hat, single.v_hat) < 1.0e-12
    assert _relative(sharded.b_hat, single.b_hat) < 1.0e-12

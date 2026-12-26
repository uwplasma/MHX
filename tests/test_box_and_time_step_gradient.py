"""Runs differentiate with respect to the box length and the time step."""

from __future__ import annotations

import jax
import pytest

from mhx.diagnostics.reduced_mhd import total_energy
from mhx.equations import mhd3d
from mhx.equations.reduced_mhd import (
    reduced_mhd_rhs,
    reduced_mhd_rhs_spectral,
    to_physical_state,
    to_spectral_state,
)
from mhx.grids import CartesianGrid
from mhx.numerics.solvers import spectral_diffusion_preconditioner
from mhx.physics.equilibria import OrszagTangEquilibrium
from mhx.state import ReducedMHDParams
from mhx.state.mhd3d import MHD3DParams, MHD3DState
from mhx.time_integrators import evolve_etdrk4, evolve_rk4

PARAMS = ReducedMHDParams(resistivity=1.0e-2, viscosity=2.0e-2)


def _final_energy(length: jax.Array, form: str) -> jax.Array:
    grid = CartesianGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(length, 5.0))
    options = {"lengths": grid.lengths, "dealiasing": "two_thirds"}
    state = OrszagTangEquilibrium().initial_state(grid)
    if form == "preconditioner":
        solve = spectral_diffusion_preconditioner(PARAMS, lengths=grid.lengths, dt=0.5)
        return total_energy(solve(state), lengths=grid.lengths)
    if form == "spectral":
        state = to_spectral_state(state)

    def rhs(value):
        if form == "spectral":
            return reduced_mhd_rhs_spectral(value, PARAMS, ny=16, **options)
        return reduced_mhd_rhs(value, PARAMS, **options)

    states = evolve_rk4(state, rhs, dt=1.0e-2, steps=20, save_every=20).states
    final = jax.tree.map(lambda leaf: leaf[-1], states)
    if form == "spectral":
        final = to_physical_state(final, ny=16)
    return total_energy(final, lengths=grid.lengths)


@pytest.mark.parametrize("form", ["spectral", "physical", "preconditioner"])
def test_box_length_gradient_matches_differences(form) -> None:
    length, step = 6.0, 1.0e-4
    difference = (
        _final_energy(length + step, form) - _final_energy(length - step, form)
    ) / (2.0 * step)
    assert abs(float(difference)) > 1.0e-3
    for derivative in (jax.grad(_final_energy), jax.jacfwd(_final_energy)):
        compiled = jax.jit(derivative, static_argnums=1)
        assert float(compiled(length, form)) == pytest.approx(float(difference), rel=1.0e-7)


def _final_energy_3d(dt: jax.Array) -> jax.Array:
    shape = (8, 8, 8)
    k = mhd3d.wavevectors(shape, (2.0, 3.0, 5.0))
    mask = mhd3d.two_thirds_mask_rfft(shape)
    noise = 0.1 * jax.random.normal(jax.random.PRNGKey(0), (2, 3, *shape))
    fields = (mhd3d.project(mhd3d.to_spectral(field) * mask, k) for field in noise)
    params = MHD3DParams(viscosity=1.0e-2, resistivity=2.0e-2)
    states = evolve_etdrk4(
        MHD3DState(*fields),
        lambda state: mhd3d.mhd3d_nonlinear(state, params, shape=shape, k=k, mask=mask),
        mhd3d.decay_rates(params, k),
        dt=dt,
        steps=5,
        save_every=5,
    ).states
    return mhd3d.energies(jax.tree.map(lambda leaf: leaf[-1], states), shape=shape)["total"]


def _final_energy_2d(dt: jax.Array) -> jax.Array:
    grid = CartesianGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(6.0, 5.0))
    states = evolve_rk4(
        OrszagTangEquilibrium().initial_state(grid),
        lambda state: reduced_mhd_rhs(state, PARAMS, lengths=grid.lengths, dealiasing="two_thirds"),
        dt=dt,
        steps=10,
        save_every=10,
    ).states
    return total_energy(jax.tree.map(lambda leaf: leaf[-1], states), lengths=grid.lengths)


@pytest.mark.parametrize("final_energy", [_final_energy_2d, _final_energy_3d])
def test_time_step_gradient_matches_differences(final_energy) -> None:
    """One explicit and one exponential scheme."""
    dt, step = 1.0e-2, 1.0e-6
    difference = float(final_energy(dt + step) - final_energy(dt - step)) / (2.0 * step)
    assert difference < 0.0
    gradient = float(jax.jit(jax.grad(final_energy))(dt))
    assert gradient == pytest.approx(difference, rel=1.0e-6)


def test_concrete_values_are_still_checked() -> None:
    with pytest.raises(ValueError, match="exceed"):
        CartesianGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(0.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        spectral_diffusion_preconditioner(PARAMS, lengths=(1.0, -1.0), dt=0.5)
    with pytest.raises(ValueError, match="dt must be positive"):
        _final_energy_2d(0.0)

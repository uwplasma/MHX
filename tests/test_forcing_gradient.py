"""A traced 3D run differentiates with respect to the amplitude of its forcing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
from mhx.equations import mhd3d
from mhx.state.mhd3d import MHD3DState

SHAPE = (8, 8, 8)


@pytest.mark.parametrize("field", ["v_hat", "b_hat"])
@pytest.mark.parametrize("integrator", ["if_rk3", "etdrk4"])
def test_forcing_amplitude_gradient(field, integrator) -> None:
    noise = mhd3d.to_spectral(jax.random.normal(jax.random.PRNGKey(3), (3, *SHAPE)))
    k = mhd3d.wavevectors(SHAPE, (2.0 * jnp.pi,) * 3)

    def energy(amplitude, force=noise):
        leaves = {"v_hat": 0.0, "b_hat": 0.0, field: amplitude * force}
        result = mhx.Simulation(
            equations="mhd3d", shape=SHAPE, equilibrium=mhx.OrszagTang3DEquilibrium(),
            integrator=integrator, viscosity=1.0e-2, resistivity=2.0e-2, dt=1.0e-2, t_end=0.1,
            save_every=5, verbose=False, forcing=MHD3DState(**leaves),
        ).run()
        return result.diagnostics["final_total_energy"], result.valid

    gradient = jax.value_and_grad(energy, has_aux=True)
    amplitudes = jnp.array([0.5, 1.0])
    (_, valid), alone = jax.jit(gradient)(0.5)
    assert valid
    difference = (energy(0.5 + 1e-4)[0] - energy(0.5 - 1e-4)[0]) / 2e-4
    assert abs(difference) > 1.0e-3
    assert float(alone) == pytest.approx(float(difference), rel=1.0e-6)
    (_, valid), batch = jax.jit(jax.vmap(gradient))(amplitudes)
    assert valid.all()
    np.testing.assert_allclose(batch[0], alone, rtol=1.0e-10)
    # A longitudinal force has no effect, so neither has its amplitude.
    longitudinal = noise - mhd3d.project(noise, k)
    slope = jax.jit(jax.grad(lambda a: energy(a, longitudinal)[0]))(0.5)
    assert abs(float(slope)) < 1.0e-12

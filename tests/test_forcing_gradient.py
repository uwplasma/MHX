"""A traced 3D run differentiates with respect to the amplitude of its forcing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
from mhx.equations import mhd3d
from mhx.state.mhd3d import MHD3DState

SHAPE = (8, 8, 8)


# One case drives both fields. The other drives the velocity and leaves the field at 0.0.
@pytest.mark.parametrize(("integrator", "driven"), [("if_rk3", 2), ("etdrk4", 1)])
def test_forcing_amplitude_gradient(integrator, driven) -> None:
    keys = jax.random.split(jax.random.PRNGKey(3))[:driven]
    noise = [mhd3d.to_spectral(jax.random.normal(key, (3, *SHAPE))) for key in keys]
    k = mhd3d.wavevectors(SHAPE, (2.0 * jnp.pi,) * 3)

    def energy(amplitudes, forces):
        leaves = [a * force for a, force in zip(amplitudes, forces, strict=True)]
        result = mhx.Simulation(
            equations="mhd3d", shape=SHAPE, equilibrium=mhx.OrszagTang3DEquilibrium(),
            integrator=integrator, viscosity=1.0e-2, resistivity=2.0e-2, dt=1.0e-2, t_end=0.1,
            save_every=5, verbose=False,
            forcing=MHD3DState(leaves[0], leaves[1] if driven == 2 else 0.0),
        ).run()
        return result.diagnostics["final_total_energy"], result.valid

    gradient = jax.value_and_grad(energy, has_aux=True)
    alone = jax.jit(gradient)
    middle = jnp.full(driven, 0.5)
    (value, valid), slopes = alone(middle, noise)
    assert valid
    assert float(value) == pytest.approx(float(energy(middle, noise)[0]), rel=1.0e-12)
    for slope, step in zip(slopes, 1.0e-4 * jnp.eye(driven), strict=True):
        difference = (alone(middle + step, noise)[0][0] - alone(middle - step, noise)[0][0]) / 2e-4
        assert abs(difference) > 1.0e-3
        assert float(slope) == pytest.approx(float(difference), rel=1.0e-6)
    pair = jnp.stack((middle, 2.0 * middle))
    (_, valid), batch = jax.jit(jax.vmap(gradient, in_axes=(0, None)))(pair, noise)
    assert valid.all()
    np.testing.assert_allclose(batch[0], slopes, rtol=1.0e-10)
    # A longitudinal force has no effect, so neither has its amplitude.
    longitudinal = [force - mhd3d.project(force, k) for force in noise]
    _, slopes = alone(middle, longitudinal)
    assert abs(slopes).max() < 1.0e-12

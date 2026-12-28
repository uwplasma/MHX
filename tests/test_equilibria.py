from __future__ import annotations

import jax.numpy as jnp
import pytest
from typer.testing import CliRunner

from mhx.benchmarks import run_linear_tearing_smoke
from mhx.cli.main import app
from mhx.config import MeshConfig, PhysicsConfig, RunConfig, TimeConfig
from mhx.diagnostics import kinetic_energy, magnetic_energy
from mhx.grids import CartesianGrid
from mhx.physics import (
    CosineTearingEquilibrium,
    PeriodicDoubleHarrisEquilibrium,
    ZeroEquilibrium,
    build_equilibrium,
    default_equilibrium_registry,
)


def test_default_equilibrium_registry_metadata_and_errors() -> None:
    registry = default_equilibrium_registry()
    assert registry.names() == (
        "abc_flow",
        "alfven_wave_collision",
        "cosine_tearing",
        "cp_alfven",
        "orszag_tang",
        "orszag_tang_3d",
        "periodic_double_harris",
        "single_mode_3d",
        "taylor_green_a",
        "taylor_green_c",
        "taylor_green_i",
        "zero",
    )
    metadata = {item.name: item for item in registry.metadata()}
    assert "current sheet" in metadata["cosine_tearing"].description
    assert "double-Harris" in metadata["periodic_double_harris"].description
    assert metadata["cosine_tearing"].parameters["perturbation_amplitude"] == pytest.approx(
        1.0e-3
    )
    with pytest.raises(ValueError, match="non-empty"):
        registry.register("", lambda _: ZeroEquilibrium())
    with pytest.raises(KeyError, match="unknown equilibrium"):
        registry.create("missing")


def test_cosine_tearing_equilibrium_parameter_controls_perturbation() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    small = CosineTearingEquilibrium(perturbation_amplitude=1.0e-3).initial_state(grid)
    large = CosineTearingEquilibrium(perturbation_amplitude=2.0e-3).initial_state(grid)
    assert small.psi.shape == (16, 16)
    perturbation_delta = large.psi - small.psi
    x, y = grid.mesh()
    expected_delta = 1.0e-3 * jnp.cos(x) * jnp.cos(y)
    assert float(jnp.max(jnp.abs(perturbation_delta - expected_delta))) < 1.0e-12
    assert float(jnp.max(jnp.abs(small.omega))) == 0.0


def test_periodic_double_harris_equilibrium_has_two_current_sheets() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(32, 32)))
    state = PeriodicDoubleHarrisEquilibrium(width=0.4).initial_state(grid)
    configured = build_equilibrium(
        "periodic_double_harris",
        {
            "width": 0.4,
            "perturbation_amplitude": 1.0e-4,
            "perturbation_mode": (0, 1),
        },
    ).initial_state(grid)
    assert state.psi.shape == (32, 32)
    assert float(jnp.abs(jnp.mean(state.psi))) < 1.0e-12
    assert float(jnp.max(jnp.abs(state.omega))) == 0.0
    assert float(jnp.max(jnp.abs(configured.psi - state.psi))) > 0.0


def test_zero_equilibrium_and_configured_run_diagnostics() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(8, 8)))
    zero = build_equilibrium("zero").initial_state(grid)
    assert float(jnp.max(jnp.abs(zero.psi))) == 0.0
    assert float(jnp.max(jnp.abs(zero.omega))) == 0.0

    cfg = RunConfig(
        mesh=MeshConfig(shape=(8, 8)),
        time=TimeConfig(t1=0.02, dt=0.01, save_every=1),
        physics=PhysicsConfig(equilibrium="zero"),
    )
    trajectory, diagnostics = run_linear_tearing_smoke(cfg)
    assert diagnostics["equilibrium"] == "zero"
    assert diagnostics["equilibrium_parameters"] == {}
    assert float(jnp.max(jnp.abs(trajectory.states.psi))) == 0.0


def test_equilibrium_cli_list() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["physics", "equilibria"])
    assert result.exit_code == 0
    assert "cosine_tearing" in result.stdout
    assert "periodic_double_harris" in result.stdout
    assert "zero" in result.stdout


@pytest.mark.parametrize("width", [0.4, 1.0e-3])
def test_double_harris_flux_is_finite_and_has_the_tanh_field(width) -> None:
    grid = CartesianGrid(shape=(64, 8), lower=(0.0, 0.0), upper=(2.0 * jnp.pi, 2.0 * jnp.pi))
    x = grid.mesh()[0]
    length = grid.lengths[0]
    exact = jnp.abs(x - 0.25 * length) - jnp.abs(x - 0.75 * length) - x
    psi = PeriodicDoubleHarrisEquilibrium(width=width).initial_state(grid).psi

    assert jnp.all(jnp.isfinite(psi))
    # Outside the sheets the flux is piecewise linear.
    assert jnp.max(jnp.abs(psi - (exact - exact.mean()))) < 1.5 * width


@pytest.mark.parametrize("lengths", [(1.0, 1.0), (3.0, 7.0), (2.0 * jnp.pi, 2.0 * jnp.pi)])
def test_orszag_tang_fills_any_periodic_box(lengths) -> None:
    grid = CartesianGrid(shape=(32, 32), lower=(0.0, 0.0), upper=lengths)
    state = build_equilibrium("orszag_tang").initial_state(grid)

    assert float(magnetic_energy(state, lengths=lengths)) == pytest.approx(0.5, rel=1.0e-6)
    assert float(kinetic_energy(state, lengths=lengths)) == pytest.approx(0.5, rel=1.0e-6)


@pytest.mark.parametrize("name", ["cosine_tearing", "periodic_double_harris", "zero"])
def test_unknown_equilibrium_parameters_raise(name) -> None:
    with pytest.raises(ValueError, match="unknown parameters.*widht"):
        build_equilibrium(name, {"widht": 0.1})


def test_advertised_equilibrium_parameters_are_accepted_by_factories() -> None:
    registry = default_equilibrium_registry()
    metadata = {item.name: item for item in registry.metadata()}
    for name, item in metadata.items():
        assert build_equilibrium(name, item.parameters) is not None
    harris_params = metadata["periodic_double_harris"].parameters
    assert harris_params["perturbation_mode"] == [0, 1]
    assert "perturbation_mode_x" not in harris_params
    assert "perturbation_mode_y" not in harris_params


def test_single_mode_refuses_a_mode_along_y() -> None:
    with pytest.raises(ValueError, match="mode_y must be 0"):
        build_equilibrium("single_mode_3d", {"mode": [1, 2, 1]})
    with pytest.raises(ValueError, match="mode must have 3 entries"):
        build_equilibrium("single_mode_3d", {"mode": [1, 0]})
    with pytest.raises(ValueError, match="integer"):
        build_equilibrium("single_mode_3d", {"mode": [1, 0.9, 1]})
    with pytest.raises(ValueError, match="integer"):
        build_equilibrium("single_mode_3d", {"mode": [1.5, 0, 1]})
    with pytest.raises(ValueError, match="integer"):
        build_equilibrium("cp_alfven", {"mode": 1.5})


def test_harris_perturbation_mode_checks_length_and_integers_even_at_zero_amplitude() -> None:
    with pytest.raises(ValueError, match="perturbation_mode must have 2 entries"):
        build_equilibrium(
            "periodic_double_harris",
            {"perturbation_amplitude": 0.0, "perturbation_mode": [0, 1, 2]},
        )
    with pytest.raises(ValueError, match="integer"):
        build_equilibrium(
            "periodic_double_harris",
            {"perturbation_amplitude": 0.0, "perturbation_mode": [0, 1.5]},
        )
    with pytest.raises(ValueError, match="perturbation_mode must have 2 entries"):
        PeriodicDoubleHarrisEquilibrium(perturbation_amplitude=0.0, perturbation_mode=(0, 1, 2))

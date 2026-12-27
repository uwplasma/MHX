from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from mhx.benchmarks import linear_tearing_initial_state, run_linear_tearing_smoke
from mhx.benchmarks.current_sheet import _dominant_low_mode_flux_amplitude
from mhx.config import MeshConfig, PhysicsConfig, RunConfig, TimeConfig
from mhx.diagnostics import (
    DiagnosticContext,
    DiagnosticSpec,
    compute_reduced_mhd_diagnostics,
    default_diagnostics_registry,
    fit_exponential_growth,
    island_width_from_mode,
    kinetic_energy,
    magnetic_divergence_linf,
    magnetic_energy,
    mode_amplitude,
    reconnected_flux_amplitude,
    rutherford_island_full_width,
    select_fit_window,
    total_energy,
    trajectory_energies,
    trajectory_mode_amplitude,
)
from mhx.diagnostics import reduced_mhd as reduced_mhd_diagnostics
from mhx.equations.arakawa_reduced_mhd import arakawa_reduced_mhd_rhs
from mhx.equations.reduced_mhd import (
    current_density,
    poisson_bracket,
    reduced_mhd_rhs,
    reduced_mhd_rhs_spectral,
    stream_function,
    to_physical_state,
    to_spectral_state,
)
from mhx.grids import CartesianGrid
from mhx.numerics.spectral import laplacian, parseval_weight, spectral_wavenumbers
from mhx.state import ReducedMHDParams, ReducedMHDState, ReducedMHDTrajectory
from mhx.time_integrators import advance_rk4, evolve_rk4


def test_poisson_bracket_vanishes_for_identical_fields() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    field = grid.sinusoid(mode=(2, 1))
    bracket = poisson_bracket(field, field, lengths=grid.lengths)
    assert float(jnp.max(jnp.abs(bracket))) < 1.0e-10


def test_stream_function_and_current_density_conventions() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(32, 32)))
    psi = grid.sinusoid(mode=(1, 0))
    omega = -psi
    phi = stream_function(omega, lengths=grid.lengths)
    assert float(jnp.max(jnp.abs(phi - psi))) < 1.0e-10
    assert float(jnp.max(jnp.abs(current_density(psi, lengths=grid.lengths) - psi))) < 1.0e-10


def test_reduced_mhd_rhs_linear_diffusion_limit() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(32, 32)))
    psi = grid.sinusoid(mode=(1, 0))
    state = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))
    params = ReducedMHDParams(resistivity=0.1, viscosity=0.0)
    rhs = reduced_mhd_rhs(state, params, lengths=grid.lengths)
    assert float(jnp.max(jnp.abs(rhs.psi + 0.1 * psi))) < 1.0e-10
    assert float(jnp.max(jnp.abs(rhs.omega))) < 1.0e-10


@pytest.mark.parametrize("dealiasing", ["none", "two_thirds"])
@pytest.mark.parametrize("shape", [(16, 16), (16, 15)])
def test_fused_spectral_rhs_matches_direct_operator(dealiasing, shape) -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    key_psi, key_omega = jax.random.split(jax.random.key(4))
    state = ReducedMHDState(
        psi=jax.random.normal(key_psi, grid.shape),
        omega=jax.random.normal(key_omega, grid.shape),
    )
    params = ReducedMHDParams(resistivity=0.03, viscosity=0.02)

    phi = stream_function(state.omega, lengths=grid.lengths)
    lap_psi = laplacian(state.psi, lengths=grid.lengths)
    reference = ReducedMHDState(
        psi=(
            -poisson_bracket(
                phi,
                state.psi,
                lengths=grid.lengths,
                dealiasing=dealiasing,
            )
            + params.resistivity * lap_psi
        ),
        omega=(
            -poisson_bracket(
                phi,
                state.omega,
                lengths=grid.lengths,
                dealiasing=dealiasing,
            )
            + poisson_bracket(
                state.psi,
                lap_psi,
                lengths=grid.lengths,
                dealiasing=dealiasing,
            )
            + params.viscosity * laplacian(state.omega, lengths=grid.lengths)
        ),
    )

    state_hat = to_spectral_state(state)
    spectral_rhs = reduced_mhd_rhs_spectral(
        state_hat,
        params,
        lengths=grid.lengths,
        dealiasing=dealiasing,
        ny=shape[1],
    )
    actual = to_physical_state(spectral_rhs, ny=shape[1])

    assert state_hat.psi.shape == (shape[0], shape[1] // 2 + 1)

    assert jnp.allclose(actual.psi, reference.psi, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(actual.omega, reference.omega, rtol=1.0e-10, atol=1.0e-10)


@pytest.mark.parametrize("shape", [(16, 16), (16, 15)])
def test_half_spectrum_energy_and_gradient_match_the_full_transform(shape) -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=shape))
    x, y = jnp.meshgrid(*(jnp.arange(n) * 2.0 * jnp.pi / n for n in shape), indexing="ij")
    state = ReducedMHDState(
        psi=jnp.cos(y) + 0.3 * jnp.cos(x + 2.0 * y), omega=0.2 * jnp.sin(2.0 * x - y)
    )
    kx, ky = (
        spectral_wavenumbers(n, length) for n, length in zip(shape, grid.lengths, strict=True)
    )
    kx, ky = kx[:, None], ky[None, :]
    k_squared = kx**2 + ky**2

    def full_rhs(state_hat, resistivity):
        def bracket(a, b):
            ax, ay, bx, by = (
                jnp.fft.ifft2(1j * k * f).real for f in (a, b) for k in (kx, ky)
            )
            return jnp.fft.fft2(ax * by - ay * bx)

        psi, omega = state_hat
        phi = jnp.where(k_squared == 0.0, 0.0, -omega / jnp.where(k_squared == 0.0, 1.0, k_squared))
        return ReducedMHDState(
            psi=-bracket(phi, psi) - resistivity * k_squared * psi,
            omega=-bracket(phi, omega) + bracket(psi, -k_squared * psi) - 0.02 * k_squared * omega,
        )

    def half_rhs(state_hat, resistivity):
        params = ReducedMHDParams(resistivity=resistivity, viscosity=0.02)
        return reduced_mhd_rhs_spectral(state_hat, params, lengths=grid.lengths, ny=shape[1])

    def loss(resistivity, rhs, state_hat, weight):
        final = advance_rk4(state_hat, lambda s: rhs(s, resistivity), dt=0.02, steps=10)
        return jnp.sum(weight * jnp.abs(final.psi) ** 2)

    full_hat = jax.tree.map(jnp.fft.fft2, state)
    value, gradient = jax.value_and_grad(loss)(0.03, full_rhs, full_hat, 1.0)
    half = jax.value_and_grad(loss)(
        0.03, half_rhs, to_spectral_state(state), parseval_weight(shape)
    )
    assert float(half[0]) == pytest.approx(float(value), rel=1.0e-13)
    assert float(half[1]) == pytest.approx(float(gradient), rel=1.0e-12)


@pytest.mark.parametrize(
    ("shape", "mode"),
    [
        ((8, 10), (1, 2)),
        ((8, 10), (4, 0)),
        ((8, 10), (0, 5)),
        ((8, 10), (4, 1)),
        ((8, 10), (2, 5)),
        ((8, 10), (4, 5)),
        ((8, 11), (4, 1)),
        ((9, 10), (1, 5)),
        ((9, 11), (4, 5)),
    ],
)
def test_energies_count_every_mode_once(shape, mode) -> None:
    lengths = (2.0 * jnp.pi, 4.0 * jnp.pi)
    i, j = jnp.meshgrid(*(jnp.arange(n) for n in shape), indexing="ij")
    wave = jnp.cos(2.0 * jnp.pi * (mode[0] * i / shape[0] + mode[1] * j / shape[1]))
    k_squared = mode[0] ** 2 + (0.5 * mode[1]) ** 2
    mean_square = float(jnp.mean(wave**2))
    state = ReducedMHDState(psi=wave + 3.0, omega=wave)
    assert float(magnetic_energy(state, lengths=lengths)) == pytest.approx(
        0.5 * k_squared * mean_square, rel=1.0e-12
    )
    assert float(kinetic_energy(state, lengths=lengths)) == pytest.approx(
        0.5 * mean_square / k_squared, rel=1.0e-12
    )


@pytest.mark.parametrize("energy", [magnetic_energy, kinetic_energy])
@pytest.mark.parametrize(
    ("shape", "lengths"), [((8, 8, 8), (1.0, 1.0)), ((8, 8), (1.0,)), ((8, 8), (1.0, 1.0, 1.0))]
)
def test_energies_need_one_two_dimensional_state(energy, shape, lengths) -> None:
    field = jnp.ones(shape)
    with pytest.raises(ValueError, match="two-dimensional"):
        energy(ReducedMHDState(psi=field, omega=field), lengths=lengths)


@pytest.mark.parametrize("shape", [(8, 10), (8, 11), (9, 11)])
def test_ideal_arakawa_rhs_conserves_the_energy(shape) -> None:
    lengths = (2.0 * jnp.pi, 2.0 * jnp.pi)
    psi, omega = jax.random.normal(jax.random.PRNGKey(0), (2, *shape))
    state = ReducedMHDState(psi=psi, omega=omega - jnp.mean(omega))
    params = ReducedMHDParams(resistivity=0.0, viscosity=0.0)
    rhs = arakawa_reduced_mhd_rhs(state, params, lengths=lengths)
    energy, rate = jax.jvp(lambda s: total_energy(s, lengths=lengths), (state,), (rhs,))
    assert abs(float(rate)) < 1.0e-12 * float(energy)


def test_energy_diagnostic_transforms_only_the_states_it_reports(monkeypatch) -> None:
    psi, omega = jax.random.normal(jax.random.PRNGKey(1), (2, 7, 8, 10))
    trajectory = ReducedMHDTrajectory(
        times=jnp.arange(1.0, 8.0), states=ReducedMHDState(psi=psi, omega=omega)
    )
    lengths = (2.0, 3.0)
    history = trajectory_energies(trajectory, lengths=lengths)
    energies = []
    original = reduced_mhd_diagnostics._mode_energy

    def counted(field, **options):
        energies.append(field.shape)
        return original(field, **options)

    monkeypatch.setattr(reduced_mhd_diagnostics, "_mode_energy", counted)
    diagnostics = compute_reduced_mhd_diagnostics(
        trajectory,
        initial_state=ReducedMHDState(psi=psi[0], omega=omega[0]),
        lengths=lengths,
        quantities=("energy",),
        mode=(1, 1),
        fit_time_window=None,
    )
    assert diagnostics["initial_total_energy"] == float(history["total"][0])
    for name in ("total", "magnetic", "kinetic"):
        assert diagnostics[f"final_{name}_energy"] == float(history[name][-1])
    # Magnetic and kinetic, for the initial and the final state.
    assert len(energies) == 4


def test_linear_tearing_smoke_runs_and_reports_energy() -> None:
    cfg = RunConfig(
        mesh=MeshConfig(shape=(16, 16)),
        time=TimeConfig(t1=0.02, dt=0.01, save_every=1),
        physics=PhysicsConfig(resistivity=1.0e-3, viscosity=1.0e-3),
    )
    trajectory, diagnostics = run_linear_tearing_smoke(cfg)
    lengths = CartesianGrid.from_mesh_config(cfg.mesh).lengths
    energies = trajectory_energies(trajectory, lengths=lengths)
    assert trajectory.states.psi.shape == (2, 16, 16)
    assert diagnostics["final_total_energy"] > 0.0
    assert diagnostics["final_total_energy"] <= diagnostics["initial_total_energy"]
    assert diagnostics["diagnostic_mode"] == [1, 1]
    assert diagnostics["gamma_fit"] < 0.0
    assert diagnostics["diagnostic_quantities"] == [
        "energy",
        "mode_growth",
        "divergence_error",
    ]
    assert diagnostics["final_magnetic_divergence_linf"] < 1.0e-10
    assert energies["total"].shape == (2,)


def test_rk4_diffusion_gradient_matches_finite_difference() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    psi = grid.sinusoid(mode=(1, 0))
    state0 = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))

    def objective(resistivity: float, checkpoint: bool = True) -> jax.Array:
        params = ReducedMHDParams(resistivity=resistivity, viscosity=0.0)

        def rhs(state: ReducedMHDState) -> ReducedMHDState:
            return reduced_mhd_rhs(state, params, lengths=grid.lengths)

        trajectory = evolve_rk4(
            state0, rhs, dt=0.01, steps=3, save_every=3, checkpoint=checkpoint
        )
        final_state = ReducedMHDState(
            psi=trajectory.states.psi[-1],
            omega=trajectory.states.omega[-1],
        )
        return magnetic_energy(final_state, lengths=grid.lengths)

    eta = 0.01
    autodiff = jax.grad(objective)(eta)
    eps = 1.0e-5
    finite_difference = (objective(eta + eps) - objective(eta - eps)) / (2.0 * eps)
    assert float(jnp.abs(autodiff - finite_difference)) < 1.0e-8
    assert float(jnp.abs(jax.grad(objective)(eta, False) - autodiff)) < 1.0e-15
    assert float(total_energy(state0, lengths=grid.lengths)) > 0.0


def test_rk4_save_stride_matches_subsampled_unit_stride() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    psi = grid.sinusoid(mode=(1, 0))
    state0 = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))
    params = ReducedMHDParams(resistivity=0.01, viscosity=0.0)

    def rhs(state: ReducedMHDState) -> ReducedMHDState:
        return reduced_mhd_rhs(state, params, lengths=grid.lengths)

    unit_stride = evolve_rk4(state0, rhs, dt=0.01, steps=9, save_every=1)
    sparse = evolve_rk4(state0, rhs, dt=0.01, steps=9, save_every=3)

    assert sparse.times.shape == (3,)
    assert jnp.allclose(sparse.times, unit_stride.times[2::3])
    assert jnp.allclose(sparse.states.psi, unit_stride.states.psi[2::3])
    assert jnp.allclose(sparse.states.omega, unit_stride.states.omega[2::3])


def test_rk4_save_stride_includes_final_tail_and_absolute_time() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(8, 8)))
    state0 = ReducedMHDState(psi=grid.sinusoid(mode=(1, 0)), omega=jnp.zeros(grid.shape))
    params = ReducedMHDParams(resistivity=0.01, viscosity=0.0)

    def rhs(state: ReducedMHDState) -> ReducedMHDState:
        return reduced_mhd_rhs(state, params, lengths=grid.lengths)

    trajectory = evolve_rk4(
        state0,
        rhs,
        dt=0.01,
        steps=10,
        save_every=4,
        t0=1.5,
    )

    assert trajectory.times.shape == (3,)
    assert jnp.allclose(trajectory.times, jnp.asarray([1.54, 1.58, 1.60]))


def test_mode_amplitude_and_growth_fit() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    x_mode = grid.cosinusoid(mode=(1, 0))
    y_mode = grid.cosinusoid(mode=(0, 1))
    state = ReducedMHDState(psi=x_mode * y_mode, omega=jnp.zeros(grid.shape))
    assert float(mode_amplitude(state, mode=(1, 1))) == pytest.approx(0.25)
    times = jnp.linspace(0.0, 1.0, 8)
    gamma = 0.4
    amplitudes = 2.0 * jnp.exp(gamma * times)
    assert float(fit_exponential_growth(times, amplitudes)) == pytest.approx(gamma)
    selected_times, selected_amplitudes = select_fit_window(
        times,
        amplitudes,
        window=(0.25, 0.75),
    )
    assert selected_times.shape[0] == 4
    assert selected_amplitudes.shape == selected_times.shape


def test_rutherford_island_width_proxy_recovers_cosine_amplitude() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(32, 32)))
    flux_amplitude = 3.0e-4
    state = ReducedMHDState(
        psi=flux_amplitude * grid.cosinusoid(mode=(1, 0)),
        omega=jnp.zeros(grid.shape),
    )
    reconnected_flux = reconnected_flux_amplitude(state, mode=(1, 0))
    expected_width = 4.0 * jnp.sqrt(flux_amplitude / 2.0)

    assert float(reconnected_flux) == pytest.approx(flux_amplitude)
    assert float(rutherford_island_full_width(reconnected_flux, magnetic_shear=2.0)) == (
        pytest.approx(float(expected_width))
    )
    assert float(island_width_from_mode(state, mode=(1, 0), magnetic_shear=2.0)) == (
        pytest.approx(float(expected_width))
    )
    with pytest.raises(ValueError, match="magnetic_shear"):
        rutherford_island_full_width(reconnected_flux, magnetic_shear=0.0)


def test_growth_fit_requires_two_samples() -> None:
    with pytest.raises(ValueError, match="at least two samples"):
        fit_exponential_growth(jnp.asarray([0.0]), jnp.asarray([1.0]))
    with pytest.raises(ValueError, match="fit window"):
        select_fit_window(jnp.asarray([0.0, 1.0]), jnp.asarray([1.0, 2.0]), window=(1.0, 0.0))


def test_trajectory_mode_amplitude_shape() -> None:
    cfg = RunConfig(
        mesh=MeshConfig(shape=(16, 16)),
        time=TimeConfig(t1=0.02, dt=0.01, save_every=1),
        physics=PhysicsConfig(resistivity=1.0e-3, viscosity=1.0e-3),
    )
    trajectory, _ = run_linear_tearing_smoke(cfg)
    amplitudes = trajectory_mode_amplitude(trajectory, mode=(1, 1))
    assert amplitudes.shape == (2,)


def test_diagnostics_registry_selects_output_sets() -> None:
    cfg = RunConfig(
        mesh=MeshConfig(shape=(16, 16)),
        time=TimeConfig(t1=0.02, dt=0.01, save_every=1),
        physics=PhysicsConfig(resistivity=1.0e-3, viscosity=1.0e-3),
    )
    trajectory, _ = run_linear_tearing_smoke(cfg)
    grid = CartesianGrid.from_mesh_config(cfg.mesh)
    state0 = linear_tearing_initial_state(grid)
    energy_only = compute_reduced_mhd_diagnostics(
        trajectory,
        initial_state=state0,
        lengths=grid.lengths,
        quantities=("energy",),
        mode=(1, 1),
        fit_time_window=None,
    )
    assert energy_only["diagnostic_quantities"] == ["energy"]
    assert "final_total_energy" in energy_only
    assert "gamma_fit" not in energy_only

    registry = default_diagnostics_registry()
    assert registry.names() == ("divergence_error", "energy", "mode_growth")
    metadata = registry.metadata()
    assert {item["name"] for item in metadata} == set(registry.names())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            DiagnosticSpec(
                name="energy",
                description="duplicate",
                output_keys=("duplicate",),
                compute=lambda context: {"duplicate": 0.0},
            )
        )
    full = registry.compute(
        ("energy", "mode_growth", "divergence_error"),
        context=compute_diagnostics_context_for_test(trajectory, state0, grid),
    )
    assert full["gamma_fit"] < 0.0
    assert full["final_magnetic_divergence_linf"] < 1.0e-10
    with pytest.raises(KeyError, match="unknown diagnostic"):
        registry.get("not_registered")


def test_magnetic_divergence_error_is_spectral_zero() -> None:
    grid = CartesianGrid.from_mesh_config(MeshConfig(shape=(16, 16)))
    psi = grid.sinusoid(mode=(2, 1))
    state = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))
    assert float(magnetic_divergence_linf(state, lengths=grid.lengths)) < 1.0e-10


def compute_diagnostics_context_for_test(trajectory, state0, grid):
    return DiagnosticContext(
        trajectory=trajectory,
        initial_state=state0,
        lengths=grid.lengths,
        mode=(1, 1),
        fit_time_window=None,
    )


@pytest.mark.parametrize("mode", [(1, 0), (0, 3), (2, 1), (0, 0), (8, 0), (8, 8)])
def test_flux_amplitude_is_the_seed_amplitude_for_every_mode(mode) -> None:
    index = 2.0 * jnp.pi * jnp.arange(16) / 16
    psi = 1.0e-3 * jnp.cos(mode[0] * index)[:, None] * jnp.cos(mode[1] * index)[None, :]
    state = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))

    assert float(reconnected_flux_amplitude(state, mode=mode)) == pytest.approx(1.0e-3)


def test_a_mode_outside_the_grid_raises(monkeypatch) -> None:
    import mhx
    from mhx.benchmarks.tearing import run_linear_tearing_smoke
    from mhx.config import DiagnosticsConfig, RunConfig

    state = ReducedMHDState(psi=jnp.zeros((16, 8)), omega=jnp.zeros((16, 8)))
    for mode in ((9, 0), (0, 5), (-9, 0)):
        with pytest.raises(ValueError, match="not resolved"):
            mode_amplitude(state, mode=mode)

    def fail_if_stepped(*args, **kwargs):
        raise AssertionError("time stepping should not start for an unresolved diagnostic mode")

    monkeypatch.setattr("mhx.simulation.run_chunks", fail_if_stepped)
    monkeypatch.setattr("mhx.benchmarks.tearing.evolve_rk4", fail_if_stepped)

    with pytest.raises(ValueError, match=r"mode \(5, 0\) is not resolved on a \(8, 8\) grid"):
        mhx.Simulation(
            shape=(8, 8),
            diagnostics=DiagnosticsConfig(quantities=("energy", "mode_growth"), mode=(5, 0)),
        ).run()

    cfg = RunConfig(
        mesh=MeshConfig(shape=(8, 8)),
        diagnostics=DiagnosticsConfig(quantities=("energy", "mode_growth"), mode=(5, 0)),
    )
    with pytest.raises(ValueError, match=r"mode \(5, 0\) is not resolved on a \(8, 8\) grid"):
        run_linear_tearing_smoke(cfg)


def test_growth_fit_leaves_out_zero_samples() -> None:
    import json

    times = jnp.linspace(0.0, 1.0, 8)
    amplitudes = 2.0 * jnp.exp(0.4 * times)

    assert float(fit_exponential_growth(times, amplitudes.at[0].set(0.0))) == pytest.approx(0.4)
    assert jnp.isnan(fit_exponential_growth(times, jnp.zeros(8)))
    assert jnp.isnan(fit_exponential_growth(times, amplitudes.at[3].set(jnp.nan)))

    zero = ReducedMHDState(psi=jnp.zeros((8, 8)), omega=jnp.zeros((8, 8)))
    saved = ReducedMHDState(psi=jnp.zeros((2, 8, 8)), omega=jnp.zeros((2, 8, 8)))
    diagnostics = compute_reduced_mhd_diagnostics(
        ReducedMHDTrajectory(jnp.asarray([1.0, 2.0]), saved),
        initial_state=zero,
        lengths=(1.0, 1.0),
        quantities=("mode_growth",),
        mode=(1, 1),
        fit_time_window=None,
    )
    assert diagnostics["gamma_fit"] is None
    assert diagnostics["fit_sample_count"] == 0.0
    json.dumps(diagnostics, allow_nan=False)


def test_initial_mode_amplitude_is_that_of_the_initial_state() -> None:
    psi = jnp.zeros((16, 16)).at[0, 0].set(256.0)
    initial = ReducedMHDState(psi=psi, omega=psi)
    saved = jnp.zeros((2, 16, 16)).at[:, 0, 0].set(128.0)
    diagnostics = compute_reduced_mhd_diagnostics(
        ReducedMHDTrajectory(jnp.asarray([1.0, 2.0]), ReducedMHDState(saved, saved)),
        initial_state=initial,
        lengths=(1.0, 1.0),
        quantities=("mode_growth",),
        mode=(1, 1),
        fit_time_window=None,
    )
    assert diagnostics["initial_mode_amplitude"] == pytest.approx(1.0)
    assert diagnostics["final_mode_amplitude"] == pytest.approx(0.5)


@pytest.mark.parametrize("mode", [(1, 0), (2, 1)])
def test_current_sheet_benchmark_reports_the_seed_amplitude(mode) -> None:
    index = 2.0 * jnp.pi * jnp.arange(16) / 16
    psi = 1.0e-3 * jnp.cos(mode[0] * index)[:, None] * jnp.cos(mode[1] * index)[None, :]
    amplitude, found = _dominant_low_mode_flux_amplitude(psi)

    assert amplitude == pytest.approx(1.0e-3)
    assert tuple(map(abs, found)) == mode

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mhx
import mhx.parallel as parallel_module
from mhx.equations.reduced_mhd import reduced_mhd_rhs_spectral, to_spectral_state
from mhx.io import read_reduced_mhd_trajectory_npz
from mhx.physics import HyperResistivityTerm
from mhx.state import ReducedMHDParams, ReducedMHDState
from mhx.time_integrators import advance_rk4

ROOT = Path(__file__).parents[1]


def test_simulation_runs_reports_plots_and_saves(tmp_path, capsys) -> None:
    simulation = mhx.Simulation(
        shape=(12, 12),
        dt=0.002,
        t_end=0.006,
        save_every=2,
        verbose=True,
    )

    result = simulation.run()
    result.print_summary()
    figure_path = result.plot(tmp_path / "summary.png")
    data_path = result.save(tmp_path / "run")
    direct_data_path = result.save(tmp_path / "direct.npz")
    loaded, diagnostics = read_reduced_mhd_trajectory_npz(data_path)

    assert result.final_time == pytest.approx(0.006)
    assert result.final_state.psi.shape == (12, 12)
    assert result.device_count == 1
    assert result.config["integrator"] == "rk4"
    assert figure_path.is_file()
    assert data_path.is_file()
    assert direct_data_path.is_file()
    assert loaded.states.psi.shape == result.trajectory.states.psi.shape
    assert diagnostics["final_total_energy"] == pytest.approx(
        result.diagnostics["final_total_energy"]
    )
    assert "MHX result" in capsys.readouterr().out


def test_simulation_uses_solvax_for_backward_euler() -> None:
    result = mhx.Simulation(
        shape=(8, 8),
        equilibrium=mhx.ZeroEquilibrium(),
        dt=0.01,
        t_end=0.02,
        save_every=1,
        integrator="backward_euler",
        verbose=False,
    ).run()

    assert result.diagnostics["implicit_converged"] is True
    assert result.diagnostics["implicit_linear_converged"] is True


def test_backward_euler_warns_without_x64() -> None:
    import jax
    import pytest

    simulation = mhx.Simulation(
        shape=(8, 8),
        equilibrium=mhx.ZeroEquilibrium(),
        dt=0.01,
        t_end=0.01,
        save_every=1,
        integrator="backward_euler",
        verbose=False,
    )
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.warns(UserWarning, match="JAX_ENABLE_X64"):
            simulation.run()
    finally:
        jax.config.update("jax_enable_x64", True)


def test_simulation_ensemble_runs_plots_and_saves(tmp_path, capsys, monkeypatch) -> None:
    equilibria = tuple(
        mhx.PeriodicDoubleHarrisEquilibrium(
            perturbation_amplitude=1.0e-3 + case * 1.0e-4
        )
        for case in range(5)
    )
    result = mhx.Simulation(
        shape=(8, 8),
        dt=0.001,
        t_end=0.002,
        save_every=1,
        verbose=True,
    ).run_ensemble(equilibria)

    result.print_summary()
    output = result.save(tmp_path / "ensemble")
    figure = result.plot(tmp_path / "ensemble.png")

    assert result.case_count == 5
    assert result.final_states.psi.shape == (5, 8, 8)
    assert result.trajectory.states.psi.shape == (5, 2, 8, 8)
    assert result.config["parallel_axis"] == "case"
    assert len(tuple(output.glob("case_*.npz"))) == 5
    assert figure.is_file()
    assert "MHX ensemble" in capsys.readouterr().out

    monkeypatch.setattr(jax, "process_index", lambda: 1)
    assert result.save(tmp_path / "not-written") == tmp_path / "not-written"
    assert result.plot(tmp_path / "not-written.png") == tmp_path / "not-written.png"
    assert not (tmp_path / "not-written").exists()
    assert not (tmp_path / "not-written.png").exists()


def test_simulation_ensemble_validates_configuration(monkeypatch) -> None:
    simulation = mhx.Simulation(
        shape=(8, 8),
        dt=0.001,
        t_end=0.002,
        device_count=2,
        verbose=False,
    )
    equilibrium = mhx.ZeroEquilibrium()

    with pytest.raises(ValueError, match="at least one"):
        simulation.run_ensemble(())
    with pytest.raises(ValueError, match="divisible"):
        simulation.run_ensemble((equilibrium,))
    with pytest.raises(ValueError, match="RK4"):
        mhx.Simulation(
            shape=(8, 8),
            dt=0.001,
            t_end=0.002,
            integrator="backward_euler",
            verbose=False,
        ).run_ensemble((equilibrium,))
    for count in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            mhx.Simulation(
                shape=(8, 8), dt=0.001, t_end=0.002, device_count=count, verbose=False
            ).run_ensemble((equilibrium,))

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="every global"):
        mhx.Simulation(
            shape=(8, 8),
            dt=0.001,
            t_end=0.002,
            device_count=1,
            verbose=False,
        ).run_ensemble((equilibrium, equilibrium))

    monkeypatch.setattr(jax, "process_count", lambda: 3)
    with pytest.raises(ValueError, match="processes"):
        simulation.run_ensemble((equilibrium,) * 4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"shape": (3, 8)}, "shape"),
        ({"dt": 0.0}, "dt"),
        ({"t_end": 0.0}, "t_end"),
        ({"save_every": 0}, "save_every"),
        ({"t_end": 0.03, "dt": 0.02}, "integer multiple"),
        ({"integrator": "unknown"}, "integrator"),
        ({"dealiasing": "unknown"}, "dealiasing"),
    ),
)
def test_simulation_rejects_invalid_settings(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        mhx.Simulation(**kwargs)


def test_spatial_sharding_validates_shape_and_device_count() -> None:
    mesh = mhx.make_device_mesh(1)
    plan = mhx.make_spatial_sharding((8, 8), 1)

    assert mesh.shape == {"device": 1}
    assert plan.device_count == 1
    assert len(mhx.available_devices()) >= 1
    with pytest.raises(ValueError, match="at least 1"):
        mhx.make_spatial_sharding((8, 8), 0)
    with pytest.raises(ValueError, match="divisible"):
        mhx.make_spatial_sharding((9, 8), 2)
    unavailable = len(mhx.available_devices()) + 1
    with pytest.raises(ValueError, match="JAX found"):
        mhx.make_spatial_sharding((8 * unavailable, 8), unavailable)


def test_initialize_distributed_passes_settings_to_jax(monkeypatch) -> None:
    initialization = {}

    def record_initialize(**kwargs) -> None:
        initialization.update(kwargs)

    monkeypatch.setattr(parallel_module.jax.distributed, "initialize", record_initialize)
    mhx.initialize_distributed(
        coordinator_address="localhost:1234",
        num_processes=2,
        process_id=1,
        local_device_ids=(0,),
    )

    assert initialization == {
        "coordinator_address": "localhost:1234",
        "num_processes": 2,
        "process_id": 1,
        "local_device_ids": (0,),
    }


def test_two_device_cpu_simulation_in_fresh_process() -> None:
    program = """
import jax
import mhx
import numpy as np

result = mhx.Simulation(
    shape=(8, 8),
    dt=0.001,
    t_end=0.002,
    save_every=1,
    device_count=2,
    verbose=False,
).run()
reference = mhx.Simulation(
    shape=(8, 8),
    dt=0.001,
    t_end=0.002,
    save_every=1,
    device_count=1,
    verbose=False,
).run()
assert result.device_count == 2
assert len(result.trajectory.states.psi.addressable_shards) == 2
assert result.trajectory.states.psi.shape == (2, 8, 8)
assert np.allclose(result.trajectory.states.psi, reference.trajectory.states.psi)
assert np.allclose(result.trajectory.states.omega, reference.trajectory.states.omega)
print(jax.device_count())
"""
    environment = os.environ.copy()
    environment["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    completed = subprocess.run(
        [sys.executable, "-c", program],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "2"


def test_two_device_cpu_ensemble_in_fresh_process() -> None:
    program = """
import mhx

equilibria = tuple(mhx.ZeroEquilibrium() for _ in range(4))
result = mhx.Simulation(
    shape=(9, 8),
    dt=0.001,
    t_end=0.002,
    save_every=1,
    device_count=2,
    verbose=False,
).run_ensemble(equilibria)
assert result.device_count == 2
assert len(result.trajectory.states.psi.addressable_shards) == 2
assert result.trajectory.states.psi.shape == (4, 2, 9, 8)
"""
    environment = os.environ.copy()
    environment["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    completed = subprocess.run(
        [sys.executable, "-c", program],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr


def test_run_prints_progress_and_raises_on_non_finite_fields(capsys) -> None:
    mhx.Simulation(shape=(16, 16), dt=0.01, t_end=0.03, save_every=2).run()
    assert "step 3/3" in capsys.readouterr().out

    unstable = mhx.Simulation(shape=(64, 64), dt=0.2, t_end=8.0, save_every=10, verbose=False)
    with (
        pytest.warns(RuntimeWarning, match="estimated stability limit"),
        pytest.raises(FloatingPointError, match="non-finite fields at step.*Set dt to"),
    ):
        unstable.run()
    with (
        pytest.warns(RuntimeWarning, match="estimated stability limit"),
        pytest.raises(FloatingPointError, match="final energy is.*Set dt to"),
    ):
        mhx.Simulation(shape=(64, 64), dt=0.2, t_end=4.0, save_every=10, verbose=False).run()


# At t = 4 the fields are finite and only the energy overflows; at t = 8 they are not.
@pytest.mark.parametrize("t_end", [4.0, 8.0])
def test_ensemble_keeps_finite_cases_next_to_a_failed_one(t_end) -> None:
    simulation = mhx.Simulation(shape=(64, 64), dt=0.2, t_end=t_end, save_every=10, verbose=False)
    good = mhx.ZeroEquilibrium()
    with (
        pytest.warns(RuntimeWarning, match="estimated stability limit"),
        pytest.warns(RuntimeWarning, match=r"non-finite fields or energy in cases \[1\]"),
    ):
        result = simulation.run_ensemble((good, simulation.equilibrium, good))
    assert result.finite.tolist() == [True, False, True]
    psi = np.asarray(result.trajectory.states.psi)
    assert np.isfinite(psi[[0, 2]]).all()
    assert np.isfinite(psi[1]).all() == (t_end == 4.0)


def test_diffusive_limit_is_the_rk4_stability_boundary() -> None:
    # The grid's shortest wave decays below the limit and grows above it.
    settings = {"shape": (8, 8), "resistivity": 0.1, "viscosity": 0.1, "verbose": False}
    limit = mhx.Simulation(**settings, dt=0.1, t_end=0.1)._diffusive_dt()
    checkerboard = jnp.cos(jnp.pi * (jnp.arange(8)[:, None] + jnp.arange(8)[None, :]))
    state = to_spectral_state(ReducedMHDState(psi=checkerboard, omega=0.0 * checkerboard))
    params = ReducedMHDParams(resistivity=0.1, viscosity=0.1)

    def growth(dt: float) -> float:
        def rhs(value):
            return reduced_mhd_rhs_spectral(value, params, lengths=(2.0 * jnp.pi,) * 2, ny=8)

        final = advance_rk4(state, rhs, dt=dt, steps=200)
        return float(jnp.abs(final.psi).max() / jnp.abs(state.psi).max())

    assert growth(0.99 * limit) < 1.0 < growth(1.01 * limit)


@pytest.mark.parametrize("ensemble", [False, True])
def test_unstable_step_runs_with_a_warning_and_a_stable_step_is_silent(
    ensemble, tmp_path, capsys
) -> None:
    def run(factor: float, **settings):
        simulation = mhx.Simulation(
            shape=(8, 8), dt=factor * limit, t_end=3 * factor * limit, save_every=2,
            resistivity=0.5, viscosity=0.5, **settings,
        )
        if ensemble:
            result = simulation.run_ensemble((simulation.equilibrium,))
            path = result.save(tmp_path) / "case_000.npz"
        else:
            result = simulation.run()
            path = result.save(tmp_path / "run.npz")
        assert np.isfinite(np.asarray(result.trajectory.states.psi)).all()
        assert result.trajectory.times[-1] == pytest.approx(3 * factor * limit)
        with np.load(path) as saved:
            return capsys.readouterr().out, "".join(str(saved[name]) for name in saved.files)

    limit = mhx.Simulation(shape=(8, 8), resistivity=0.5, viscosity=0.5)._diffusive_dt()
    with pytest.warns(RuntimeWarning, match="UNSTABLE TIME STEP") as caught:
        printed, saved = run(1.01)
    text = str(caught[0].message)
    assert len(caught) == 1
    assert f"dt = {1.01 * limit:g}" in text
    assert f"limit {limit:.3g}" in text
    assert f"Set dt to {0.99 * limit:.3g} or less" in text
    assert printed.count(text) == 2
    assert text in saved

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        outputs = [run(0.99)]
        if not ensemble:
            outputs.append(run(1.01, integrator="backward_euler"))
    for printed, saved in outputs:
        assert "UNSTABLE" not in printed
        assert "time_step_warning" not in saved


def test_wave_limit_of_a_uniform_field() -> None:
    # psi = cos(y) has |B| <= 1 along x, so the fastest wave has rate n // 3.
    simulation = mhx.Simulation(shape=(32, 32))
    y = 2.0 * jnp.pi * jnp.arange(32) / 32
    psi = jnp.broadcast_to(jnp.cos(y), (32, 32))
    state = ReducedMHDState(psi=psi, omega=jnp.zeros_like(psi))
    assert float(simulation._stable_dt(state)) == pytest.approx(8.0**0.5 / 10.0)


def test_simulation_result_arrays_are_finite() -> None:
    result = mhx.Simulation(
        shape=(8, 8),
        dt=0.001,
        t_end=0.002,
        save_every=1,
        device_count=1,
        verbose=False,
    ).run()

    assert np.isfinite(np.asarray(result.trajectory.states.psi)).all()
    assert np.isfinite(np.asarray(result.trajectory.states.omega)).all()


def test_checked_strong_scaling_measurements_are_finite_and_faster() -> None:
    data_dir = ROOT / "docs" / "_static" / "performance"

    for name in (
        "cpu_ensemble_strong_scaling.json",
        "gpu_ensemble_strong_scaling.json",
    ):
        data = json.loads((data_dir / name).read_text(encoding="utf-8"))
        times = np.asarray(data["run_seconds"])
        samples = np.asarray(data["run_samples_seconds"])
        speedup = np.asarray(data["speedup"])

        assert data["finite"] is True
        assert data["parallel_axis"] == "independent_case"
        assert np.isfinite(times).all()
        assert samples.shape == (len(times), data["samples_per_count"])
        assert np.allclose(times, np.median(samples, axis=1))
        assert (times > 0.0).all()
        assert np.allclose(speedup, times[0] / times)
        assert speedup[-1] > 1.5

    assert (ROOT / "docs" / "_static" / "readme" / "strong_scaling.webp").is_file()


def test_records_name_the_box_the_terms_and_every_equilibrium(tmp_path) -> None:
    settings = dict(dt=0.001, t_end=0.001, verbose=False)
    result = mhx.Simulation(
        shape=(8, 8), terms=(HyperResistivityTerm(eta4=1.0e-6),), **settings
    ).run()
    assert result.config["terms"] == [
        {"name": "hyper_resistivity", "parameters": {"eta4": 1.0e-6, "nu4": 0.0}}
    ]
    saved = result.save(tmp_path / "direct.npz")
    with np.load(saved) as data:
        saved_config = json.loads(str(data["config_json"]))
    assert saved_config["solver"]["preconditioner"] == "spectral_diffusion"
    assert saved_config["diagnostics"]["quantities"] == ["energy", "divergence_error"]

    cases = (mhx.CosineTearingEquilibrium(), mhx.ZeroEquilibrium())
    ensemble = mhx.Simulation(shape=(8, 8), **settings).run_ensemble(cases)
    ensemble.save(tmp_path)
    for index, name in enumerate(("cosine_tearing", "zero")):
        with np.load(tmp_path / f"case_{index:03d}.npz") as data:
            assert json.loads(str(data["config_json"]))["equilibrium"]["name"] == name

    for equations in ("mhd3d", "compressible"):
        config = mhx.Simulation(
            equations=equations,
            shape=(8, 8, 4),
            upper=(4.0, 5.0, 6.0),
            lower=(0.0,) * 3,
            guide_field=(0.0, 0.0, 1.0),
            equilibrium=mhx.OrszagTang3DEquilibrium(beta=0.5),
            **settings,
        ).run().config
        assert config["upper"] == [4.0, 5.0, 6.0]
        assert config["guide_field"] == [0.0, 0.0, 1.0]
        assert config["integrator"] == "if_rk3"
        assert config["equilibrium_parameters"] == {"beta": 0.5}


@pytest.mark.parametrize(
    ("equations", "setting", "value"),
    [
        ("compressible", "integrator", "etdrk4"),
        ("compressible", "dissipation_order", 2),
        ("compressible", "forcing", object()),
        ("compressible", "terms", (object(),)),
        ("compressible", "dealiasing", "none"),
        ("mhd3d", "terms", (object(),)),
        ("mhd3d", "dealiasing", "none"),
        ("reduced_mhd", "dissipation_order", 2),
        ("reduced_mhd", "forcing", object()),
    ],
)
def test_settings_the_model_ignores_are_rejected(equations, setting, value) -> None:
    shape = (8, 8) if equations == "reduced_mhd" else (8, 8, 4)
    mhx.Simulation(equations=equations, shape=shape)
    with pytest.raises(ValueError, match=f"{equations}.*does not support {setting}"):
        mhx.Simulation(equations=equations, shape=shape, **{setting: value})


def test_supported_model_settings_are_still_accepted() -> None:
    mhx.Simulation(
        equations="mhd3d",
        shape=(8, 8, 4),
        integrator="etdrk4",
        dissipation_order=2,
        forcing=object(),
    )
    mhx.Simulation(terms=(object(),), dealiasing="none")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"resistivity": -0.05}, "resistivity must be non-negative, got -0.05"),
        ({"viscosity": -0.05}, "viscosity must be non-negative, got -0.05"),
        (
            {"equations": "mhd3d", "bulk_viscosity": -1.0},
            "bulk_viscosity must be non-negative, got -1.0",
        ),
        ({"upper": (0.0, 1.0)}, "upper must exceed lower"),
        ({"equations": "mhd3d", "lower": (0.0,) * 3, "upper": (1.0, 1.0, 0.0)}, "upper must"),
        ({"equations": "mhd3d", "lower": (2.0,) * 3, "upper": (1.0,) * 3}, "upper must"),
        ({"equations": "mhd3d", "lower": (0.0,) * 3}, "same length"),
        ({"resistivity": float("nan")}, "resistivity must be finite, got nan"),
        ({"resistivity": float("inf")}, "resistivity must be finite, got inf"),
        ({"viscosity": float("nan")}, "viscosity must be finite, got nan"),
        ({"viscosity": float("inf")}, "viscosity must be finite, got inf"),
        (
            {"equations": "mhd3d", "bulk_viscosity": float("nan")},
            "bulk_viscosity must be finite, got nan",
        ),
        (
            {"equations": "mhd3d", "bulk_viscosity": float("inf")},
            "bulk_viscosity must be finite, got inf",
        ),
        ({"upper": (float("nan"), 1.0)}, "lower and upper must be finite"),
        ({"upper": (float("inf"), 1.0)}, "lower and upper must be finite"),
        ({"lower": (float("-inf"), 0.0)}, "lower and upper must be finite"),
    ],
)
def test_impossible_boxes_and_coefficients_are_rejected(settings, message) -> None:
    shape = (8, 8, 4) if "equations" in settings else (8, 8)
    with pytest.raises(ValueError, match=message):
        mhx.Simulation(shape=shape, **settings)


def test_traced_coefficients_and_boxes_check_known_values_per_argument() -> None:
    mhx.Simulation(shape=(8, 8), resistivity=0.0, viscosity=0.0)

    @jax.jit
    def traced_ok(eta, nu, lx):
        sim = mhx.Simulation(
            shape=(8, 8),
            lower=(0.0, 0.0),
            upper=(lx, 1.0),
            resistivity=eta,
            viscosity=nu,
        )
        return sim.resistivity + sim.viscosity + sim.upper[0]

    assert float(traced_ok(jnp.array(0.0), jnp.array(1.0e-3), jnp.array(2.0))) == pytest.approx(
        2.001
    )

    with pytest.raises(ValueError, match="viscosity must be non-negative, got -0.01"):
        jax.jit(lambda eta: mhx.Simulation(shape=(8, 8), resistivity=eta, viscosity=-0.01).dt)(
            jnp.array(1.0e-3)
        )

    with pytest.raises(ValueError, match="lower and upper must be finite"):
        jax.jit(
            lambda hi: mhx.Simulation(
                shape=(8, 8), lower=(float("nan"), 0.0), upper=(hi, 1.0)
            ).dt
        )(jnp.array(1.0))

    lo, hi = jnp.array(2.0), jnp.array(1.0)

    def reversed_box(x):
        return mhx.Simulation(
            shape=(8, 8), lower=(lo, 0.0), upper=(hi, 1.0), viscosity=x
        ).viscosity

    with pytest.raises(ValueError, match="upper must exceed lower"):
        reversed_box(0.01)
    with pytest.raises(ValueError, match="upper must exceed lower"):
        jax.jit(reversed_box)(0.01)

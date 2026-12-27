from __future__ import annotations

from pathlib import Path

import pytest

from mhx.config import (
    DiagnosticsConfig,
    MeshConfig,
    NumericsConfig,
    PhysicsConfig,
    RunConfig,
    TimeConfig,
    load_config,
)


def test_load_example_config() -> None:
    cfg = load_config("examples/linear_tearing.toml")
    assert cfg.name == "linear_tearing_smoke"
    assert cfg.mesh.shape == (32, 32)
    assert cfg.physics.equilibrium == "cosine_tearing"
    assert cfg.physics.equilibrium_parameters["perturbation_amplitude"] == pytest.approx(1.0e-3)
    assert cfg.physics.resistivity == pytest.approx(1.0e-3)
    assert cfg.diagnostics.quantities == ("energy", "mode_growth", "divergence_error")
    assert cfg.diagnostics.mode == (1, 1)
    assert cfg.diagnostics.fit_time_window == (0.02, 0.1)


def test_config_roundtrip_dict_and_toml() -> None:
    cfg = RunConfig()
    data = cfg.to_dict()
    assert data["api_version"] == "v1"
    assert data["mesh"]["shape"] == [32, 32]
    assert data["diagnostics"]["quantities"] == ["energy", "mode_growth", "divergence_error"]
    assert data["physics"]["plugin_modules"] == []
    assert data["physics"]["plugin_entry_point_groups"] == []
    assert data["diagnostics"]["plugin_modules"] == []
    assert data["diagnostics"]["plugin_entry_point_groups"] == []
    assert data["diagnostics"]["mode"] == [1, 1]
    assert data["diagnostics"]["fit_time_window"] is None
    assert data["numerics"]["spatial_method"] == "fft_pseudospectral"
    assert data["numerics"]["dealiasing"] == "two_thirds"
    assert data["numerics"]["time_integrator"] == "rk4"
    assert "[mesh]" in cfg.to_toml()
    assert 'spatial_method = "fft_pseudospectral"' in cfg.to_toml()
    assert "plugin_modules = []" in cfg.to_toml()
    assert "plugin_entry_point_groups = []" in cfg.to_toml()
    assert cfg.with_output_dir("outputs/other").output_dir.as_posix() == "outputs/other"


def test_load_config_enforces_public_api_version(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text('api_version = "v2"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported API version"):
        load_config(config_path)

    config_path.write_text('api_version = "v1"\n', encoding="utf-8")
    assert load_config(config_path).to_dict()["api_version"] == "v1"

    config_path.write_text('name = "implicit_v1"\n', encoding="utf-8")
    monkeypatch.setenv("MHX_API_VERSION", "v2")
    with pytest.raises(ValueError, match="unsupported API version"):
        load_config(config_path)


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="mesh.shape"):
        MeshConfig(shape=(2, 32)).validated()
    with pytest.raises(ValueError, match="2 or 3 entries"):
        MeshConfig.from_mapping({"shape": [8]})
    with pytest.raises(ValueError, match="must have length"):
        MeshConfig.from_mapping({"shape": [8, 8], "lower": [0.0]})
    with pytest.raises(ValueError, match="must not be None"):
        MeshConfig.from_mapping({"shape": None})
    with pytest.raises(ValueError, match="mesh.upper"):
        MeshConfig(upper=(0.0, 1.0)).validated()
    with pytest.raises(ValueError, match="time.t1"):
        TimeConfig(t0=1.0, t1=1.0).validated()
    with pytest.raises(ValueError, match="time.dt"):
        TimeConfig(dt=0.0).validated()
    with pytest.raises(ValueError, match="time.save_every"):
        TimeConfig(save_every=0).validated()
    with pytest.raises(ValueError, match="integer number"):
        _ = TimeConfig(t1=1.0, dt=0.3).steps
    with pytest.raises(ValueError, match="equilibrium"):
        PhysicsConfig(equilibrium="").validated()
    with pytest.raises(ValueError, match="resistivity"):
        PhysicsConfig(resistivity=-1.0).validated()
    with pytest.raises(ValueError, match="viscosity"):
        PhysicsConfig(viscosity=-1.0).validated()
    with pytest.raises(ValueError, match="plugin_entry_point_groups"):
        PhysicsConfig(plugin_entry_point_groups=("group", "group")).validated()
    with pytest.raises(ValueError, match="fit_time_window"):
        DiagnosticsConfig(fit_time_window=(1.0, 0.0)).validated()
    with pytest.raises(ValueError, match="quantities"):
        DiagnosticsConfig(quantities=()).validated()
    with pytest.raises(ValueError, match="unique"):
        DiagnosticsConfig(quantities=("energy", "energy")).validated()
    with pytest.raises(ValueError, match="plugin_entry_point_groups"):
        DiagnosticsConfig(plugin_entry_point_groups=("group", "group")).validated()
    with pytest.raises(ValueError, match="dealiasing"):
        NumericsConfig(dealiasing="invalid").validated()
    with pytest.raises(ValueError, match="time_integrator"):
        NumericsConfig(time_integrator="bdf2").validated()
    with pytest.raises(ValueError, match="rtol"):
        NumericsConfig(rtol=0.0).validated()
    with pytest.raises(ValueError, match="spatial_method"):
        NumericsConfig(spatial_method="finite_volume").validated()
    with pytest.raises(ValueError, match="linear_solver"):
        NumericsConfig(linear_solver="direct").validated()
    with pytest.raises(ValueError, match="nonlinear_solver"):
        NumericsConfig(nonlinear_solver="fixed_point").validated()
    with pytest.raises(ValueError, match="preconditioner"):
        NumericsConfig(preconditioner="ilu").validated()
    with pytest.raises(ValueError, match="atol"):
        NumericsConfig(atol=-1.0).validated()
    with pytest.raises(ValueError, match="linear_restart"):
        NumericsConfig(linear_restart=0).validated()
    with pytest.raises(ValueError, match="linear_max_restarts"):
        NumericsConfig(linear_max_restarts=0).validated()
    with pytest.raises(ValueError, match="nonlinear_max_steps"):
        NumericsConfig(nonlinear_max_steps=0).validated()


def test_legacy_spectral_method_maps_to_explicit_spatial_method() -> None:
    numerics = NumericsConfig.from_mapping({"method": "spectral"})

    assert numerics.spatial_method == "fft_pseudospectral"


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"tmie": {}}, "'tmie' at the top level; did you mean 'time'"),
        ({"physics": {"resistivty": 1.0}}, "'resistivty' in .physics.; did you mean 'resistivity'"),
        ({"mesh": {"shpae": [8, 8]}}, "did you mean 'shape'"),
        ({"time": {"dt_max": 1.0, "zzz": 1.0}}, "in .time."),
        ({"numerics": {"zzz": 1}}, "known: spatial_method"),
        ({"diagnostics": {"quantity": []}}, "did you mean 'quantities'"),
    ],
)
def test_unknown_keys_raise_and_name_the_nearest_key(table, message) -> None:
    with pytest.raises(ValueError, match=message):
        RunConfig.from_mapping(table)


def test_quotes_and_backslashes_survive_a_toml_round_trip(tmp_path: Path) -> None:
    original = RunConfig(name='a "quoted" name', output_dir=Path("out\\é"))
    path = tmp_path / "run.toml"
    path.write_text(original.to_toml(), encoding="utf-8")

    assert load_config(path) == original


@pytest.mark.parametrize(
    ("toml_text", "section"),
    [
        ("mesh = false\n", "mesh"),
        ("physics = []\n", "physics"),
        ("time = 0\n", "time"),
        ('diagnostics = ""\n', "diagnostics"),
        ("numerics = 0\n", "numerics"),
        ("[physics]\nequilibrium_parameters = false\n", "equilibrium_parameters"),
        ("[physics]\nterm_parameters = []\n", "term_parameters"),
    ],
)
def test_non_table_config_sections_raise_instead_of_defaulting(
    tmp_path: Path, toml_text: str, section: str
) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"\[{section}\] must be a table"):
        load_config(path)


def test_explicit_none_section_raises_while_absent_section_uses_default() -> None:
    assert RunConfig.from_mapping({}) == RunConfig()
    with pytest.raises(ValueError, match=r"\[mesh\] must be a table"):
        RunConfig.from_mapping({"mesh": None})


@pytest.mark.parametrize("raw_mode", ["false", "true", "1.5"])
def test_toml_scalar_mode_rejects_booleans_and_fractional_values(
    tmp_path: Path, raw_mode: str
) -> None:
    from mhx.physics.equilibria import build_equilibrium

    path = tmp_path / "cp_alfven.toml"
    path.write_text(
        "[mesh]\nshape = [8, 8, 8]\n"
        '[physics]\nmodel = "mhd3d"\nequilibrium = "cp_alfven"\n'
        f"[physics.equilibrium_parameters]\nmode = {raw_mode}\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    with pytest.raises(ValueError, match="integer"):
        build_equilibrium(cfg.physics.equilibrium, cfg.physics.equilibrium_parameters)


@pytest.mark.parametrize(
    ("raw_mode", "expected"),
    [("2", 2), ("2.0", 2), ("9007199254740993", 9007199254740993)],
)
def test_toml_scalar_mode_preserves_exact_integers_and_accepts_integer_floats(
    tmp_path: Path, raw_mode: str, expected: int
) -> None:
    from mhx.physics.equilibria import build_equilibrium

    path = tmp_path / "cp_alfven.toml"
    path.write_text(
        "[mesh]\nshape = [8, 8, 8]\n"
        '[physics]\nmodel = "mhd3d"\nequilibrium = "cp_alfven"\n'
        f"[physics.equilibrium_parameters]\nmode = {raw_mode}\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    eq = build_equilibrium(cfg.physics.equilibrium, cfg.physics.equilibrium_parameters)
    assert eq.mode == expected and type(eq.mode) is int


@pytest.mark.parametrize(
    ("toml_text", "field"),
    [
        ("[mesh]\nshape = [8.5, 8]\n", "mesh.shape"),
        ("[mesh]\nshape = [true, 8]\n", "mesh.shape"),
        ("[diagnostics]\nmode = [1, 0.9]\n", "diagnostics.mode"),
        ("[diagnostics]\nmode = [1, false]\n", "diagnostics.mode"),
    ],
)
def test_config_integer_tuples_reject_fractional_and_bool_entries(
    tmp_path: Path, toml_text: str, field: str
) -> None:
    path = tmp_path / "bad_tuple.toml"
    path.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=f"{field} must be an integer"):
        load_config(path)


def test_config_integer_tuples_accept_integer_valued_floats(tmp_path: Path) -> None:
    path = tmp_path / "float_ints.toml"
    path.write_text(
        "[mesh]\nshape = [64.0, 32.0]\n[diagnostics]\nmode = [1.0, 2.0]\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.mesh.shape == (64, 32)
    assert all(type(v) is int for v in cfg.mesh.shape)
    assert cfg.diagnostics.mode == (1, 2)
    assert all(type(v) is int for v in cfg.diagnostics.mode)

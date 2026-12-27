"""Configuration schema for rebuilt MHX runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from mhx._checks import require_int, require_positive
from mhx.versioning import require_supported_api_version

try:  # pragma: no cover - exercised only on Python 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


def _tuple_from(value: Any, *, length: int, name: str, cast: type) -> tuple[Any, ...]:
    if value is None:
        raise ValueError(f"{name} must not be None")
    if cast is int:
        values = tuple(require_int(item, name=name) for item in value)
    else:
        values = tuple(cast(item) for item in value)
    if len(values) != length:
        raise ValueError(f"{name} must have length {length}, got {len(values)}")
    return values


def _section_mapping(mapping: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """Return a section table if present, or raise when an explicit entry is not a table."""
    if name not in mapping:
        return None
    value = mapping[name]
    if not isinstance(value, Mapping):
        raise ValueError(f"[{name}] must be a table, got {type(value).__name__}")
    return value


def _known_keys(
    mapping: Mapping[str, Any] | None, cls: type, section: str = "", extra: str = ""
) -> dict[str, Any]:
    """Return the table, or raise on a non-table or unknown key."""
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        place = f"[{section}]" if section else "configuration"
        raise ValueError(f"{place} must be a table, got {type(mapping).__name__}")
    known = [item.name for item in fields(cls)] + [extra] * bool(extra)
    for key in mapping:
        if key not in known:
            close = get_close_matches(str(key), known, n=1)
            hint = f"did you mean {close[0]!r}?" if close else f"known: {', '.join(known)}"
            place = f"in [{section}]" if section else "at the top level"
            raise ValueError(f"unknown configuration key {key!r} {place}; {hint}")
    return dict(mapping)


@dataclass(frozen=True)
class MeshConfig:
    """Uniform Cartesian mesh configuration with two or three periodic axes."""

    shape: tuple[int, ...] = (32, 32)
    lower: tuple[float, ...] = (0.0, 0.0)
    upper: tuple[float, ...] = (6.283185307179586, 6.283185307179586)
    periodic: tuple[bool, ...] = (True, True)

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> MeshConfig:
        mapping = _known_keys(mapping, cls, "mesh")
        raw_shape = mapping.get("shape", cls.shape)
        if raw_shape is None:
            raise ValueError("mesh.shape must not be None")
        if len(raw_shape) not in (2, 3):
            raise ValueError("mesh.shape must have 2 or 3 entries")
        ndim = len(raw_shape)
        return cls(
            shape=_tuple_from(raw_shape, length=ndim, name="mesh.shape", cast=int),
            lower=_tuple_from(
                mapping.get("lower", (0.0,) * ndim),
                length=ndim,
                name="mesh.lower",
                cast=float,
            ),
            upper=_tuple_from(
                mapping.get("upper", (2.0 * math.pi,) * ndim),
                length=ndim,
                name="mesh.upper",
                cast=float,
            ),
            periodic=_tuple_from(
                mapping.get("periodic", (True,) * ndim),
                length=ndim,
                name="mesh.periodic",
                cast=bool,
            ),
        ).validated()

    def validated(self) -> MeshConfig:
        if len(self.shape) not in (2, 3):
            raise ValueError("mesh.shape must have 2 or 3 entries")
        for name in ("lower", "upper", "periodic"):
            if len(getattr(self, name)) != len(self.shape):
                raise ValueError(f"mesh.{name} must have {len(self.shape)} entries")
        if any(points < 4 for points in self.shape):
            raise ValueError("mesh.shape entries must be >= 4")
        require_positive(
            "mesh.upper entries must exceed mesh.lower",
            *(hi - lo for lo, hi in zip(self.lower, self.upper, strict=True)),
        )
        return self


@dataclass(frozen=True)
class TimeConfig:
    """Time integration controls."""

    t0: float = 0.0
    t1: float = 0.1
    dt: float = 0.01
    save_every: int = 1

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> TimeConfig:
        mapping = _known_keys(mapping, cls, "time")
        return cls(
            t0=float(mapping.get("t0", cls.t0)),
            t1=float(mapping.get("t1", cls.t1)),
            dt=float(mapping.get("dt", cls.dt)),
            save_every=int(mapping.get("save_every", cls.save_every)),
        ).validated()

    def validated(self) -> TimeConfig:
        if self.t1 <= self.t0:
            raise ValueError("time.t1 must exceed time.t0")
        if self.dt <= 0.0:
            raise ValueError("time.dt must be positive")
        if self.save_every < 1:
            raise ValueError("time.save_every must be >= 1")
        return self

    @property
    def steps(self) -> int:
        """Return the validated number of fixed steps in ``[t0, t1]``."""
        validated = self.validated()
        step_count = (validated.t1 - validated.t0) / validated.dt
        if not math.isclose(
            step_count,
            round(step_count),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError("time interval must contain an integer number of time.dt steps")
        return int(round(step_count))


PHYSICS_MODELS = ("reduced_mhd_linear_tearing", "reduced_mhd", "mhd3d", "compressible")
MODELS_2D = ("reduced_mhd_linear_tearing", "reduced_mhd")
INTEGRATORS_2D = ("rk4", "backward_euler")
INTEGRATORS_3D = ("rk4", "if_rk3", "etdrk4")


def _parameter_value(value: Any) -> Any:
    """Keep list, bool, and int equilibrium parameters and cast other scalars to float."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (bool, int)):
        return value
    return float(value)


@dataclass(frozen=True)
class PhysicsConfig:
    """Physics model parameters.

    ``model`` selects the equations: ``reduced_mhd_linear_tearing`` is the
    lightweight smoke workflow; ``reduced_mhd``, ``mhd3d`` and ``compressible``
    run through :class:`mhx.Simulation`.
    """

    model: str = "reduced_mhd_linear_tearing"
    equilibrium: str = "cosine_tearing"
    equilibrium_parameters: dict[str, Any] = field(default_factory=dict)
    resistivity: float = 1.0e-3
    viscosity: float = 1.0e-3
    guide_field: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dissipation_order: int = 1
    sound_speed: float = 1.0
    bulk_viscosity: float = 0.0
    plugin_modules: tuple[str, ...] = ()
    plugin_entry_point_groups: tuple[str, ...] = ()
    rhs_terms: tuple[str, ...] = ()
    term_parameters: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> PhysicsConfig:
        mapping = _known_keys(mapping, cls, "physics")
        raw_eq_params = _section_mapping(mapping, "equilibrium_parameters") or {}
        raw_term_params = _section_mapping(mapping, "term_parameters") or {}
        term_parameters: dict[str, dict[str, float]] = {}
        for name, parameters in raw_term_params.items():
            if not isinstance(parameters, Mapping):
                raise ValueError(
                    f"[physics.term_parameters.{name}] must be a table, "
                    f"got {type(parameters).__name__}"
                )
            term_parameters[str(name)] = {
                str(key): float(value) for key, value in parameters.items()
            }
        return cls(
            model=str(mapping.get("model", cls.model)),
            equilibrium=str(mapping.get("equilibrium", cls.equilibrium)),
            equilibrium_parameters={
                str(key): _parameter_value(value) for key, value in raw_eq_params.items()
            },
            resistivity=float(mapping.get("resistivity", cls.resistivity)),
            viscosity=float(mapping.get("viscosity", cls.viscosity)),
            guide_field=_tuple_from(
                mapping.get("guide_field", cls.guide_field),
                length=3,
                name="physics.guide_field",
                cast=float,
            ),
            dissipation_order=int(mapping.get("dissipation_order", cls.dissipation_order)),
            sound_speed=float(mapping.get("sound_speed", cls.sound_speed)),
            bulk_viscosity=float(mapping.get("bulk_viscosity", cls.bulk_viscosity)),
            plugin_modules=tuple(
                str(item) for item in mapping.get("plugin_modules", cls.plugin_modules)
            ),
            plugin_entry_point_groups=tuple(
                str(item)
                for item in mapping.get(
                    "plugin_entry_point_groups",
                    cls.plugin_entry_point_groups,
                )
            ),
            rhs_terms=tuple(str(item) for item in mapping.get("rhs_terms", cls.rhs_terms)),
            term_parameters=term_parameters,
        ).validated()

    def validated(self) -> PhysicsConfig:
        if self.model not in PHYSICS_MODELS:
            raise ValueError(
                f"physics.model must be one of {', '.join(PHYSICS_MODELS)}, got {self.model!r}"
            )
        if not self.equilibrium:
            raise ValueError("physics.equilibrium must be non-empty")
        if self.dissipation_order < 1:
            raise ValueError("physics.dissipation_order must be >= 1")
        if self.sound_speed <= 0.0:
            raise ValueError("physics.sound_speed must be positive")
        if self.bulk_viscosity < 0.0:
            raise ValueError("physics.bulk_viscosity must be non-negative")
        if self.resistivity < 0.0:
            raise ValueError("physics.resistivity must be non-negative")
        if self.viscosity < 0.0:
            raise ValueError("physics.viscosity must be non-negative")
        if len(set(self.plugin_modules)) != len(self.plugin_modules):
            raise ValueError("physics.plugin_modules entries must be unique")
        if len(set(self.plugin_entry_point_groups)) != len(self.plugin_entry_point_groups):
            raise ValueError("physics.plugin_entry_point_groups entries must be unique")
        unknown_parameters = sorted(set(self.term_parameters) - set(self.rhs_terms))
        if unknown_parameters:
            raise ValueError(
                "physics.term_parameters contains entries not listed in physics.rhs_terms: "
                + ", ".join(unknown_parameters)
            )
        return self


@dataclass(frozen=True)
class NumericsConfig:
    """Spatial, temporal, and algebraic numerical controls."""

    spatial_method: str = "fft_pseudospectral"
    dealiasing: str = "two_thirds"
    time_integrator: str = "rk4"
    linear_solver: str = "solvax_gmres"
    nonlinear_solver: str = "solvax_newton_krylov"
    preconditioner: str = "spectral_diffusion"
    rtol: float = 1.0e-9
    atol: float = 1.0e-11
    linear_restart: int = 30
    linear_max_restarts: int = 10
    nonlinear_max_steps: int = 20
    enable_x64: bool = True
    enable_jit: bool = True
    device_count: int | None = None

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> NumericsConfig:
        mapping = _known_keys(mapping, cls, "numerics", extra="method")
        legacy_method = mapping.get("method")
        spatial_method = mapping.get("spatial_method")
        if spatial_method is None and legacy_method is not None:
            spatial_method = (
                "fft_pseudospectral" if str(legacy_method) == "spectral" else legacy_method
            )
        return cls(
            spatial_method=str(spatial_method or cls.spatial_method),
            dealiasing=str(mapping.get("dealiasing", cls.dealiasing)),
            time_integrator=str(mapping.get("time_integrator", cls.time_integrator)),
            linear_solver=str(mapping.get("linear_solver", cls.linear_solver)),
            nonlinear_solver=str(mapping.get("nonlinear_solver", cls.nonlinear_solver)),
            preconditioner=str(mapping.get("preconditioner", cls.preconditioner)),
            rtol=float(mapping.get("rtol", cls.rtol)),
            atol=float(mapping.get("atol", cls.atol)),
            linear_restart=int(mapping.get("linear_restart", cls.linear_restart)),
            linear_max_restarts=int(
                mapping.get("linear_max_restarts", cls.linear_max_restarts)
            ),
            nonlinear_max_steps=int(
                mapping.get("nonlinear_max_steps", cls.nonlinear_max_steps)
            ),
            enable_x64=bool(mapping.get("enable_x64", cls.enable_x64)),
            enable_jit=bool(mapping.get("enable_jit", cls.enable_jit)),
            device_count=(
                None
                if mapping.get("device_count", cls.device_count) is None
                else int(mapping["device_count"])
            ),
        ).validated()

    def validated(self) -> NumericsConfig:
        if self.spatial_method != "fft_pseudospectral":
            raise ValueError(
                "numerics.spatial_method must be 'fft_pseudospectral', "
                f"got {self.spatial_method!r}"
            )
        if self.dealiasing not in {"none", "two_thirds"}:
            raise ValueError("numerics.dealiasing must be 'none' or 'two_thirds'")
        if self.time_integrator not in {"rk4", "backward_euler", "if_rk3", "etdrk4"}:
            raise ValueError(
                "numerics.time_integrator must be 'rk4', 'backward_euler', 'if_rk3' or 'etdrk4'"
            )
        if self.device_count is not None and self.device_count < 1:
            raise ValueError("numerics.device_count must be >= 1")
        if self.linear_solver != "solvax_gmres":
            raise ValueError("numerics.linear_solver must be 'solvax_gmres'")
        if self.nonlinear_solver != "solvax_newton_krylov":
            raise ValueError(
                "numerics.nonlinear_solver must be 'solvax_newton_krylov'"
            )
        if self.preconditioner not in {"none", "spectral_diffusion"}:
            raise ValueError(
                "numerics.preconditioner must be 'none' or 'spectral_diffusion'"
            )
        if self.rtol <= 0.0:
            raise ValueError("numerics.rtol must be positive")
        if self.atol < 0.0:
            raise ValueError("numerics.atol must be non-negative")
        if self.linear_restart < 1:
            raise ValueError("numerics.linear_restart must be >= 1")
        if self.linear_max_restarts < 1:
            raise ValueError("numerics.linear_max_restarts must be >= 1")
        if self.nonlinear_max_steps < 1:
            raise ValueError("numerics.nonlinear_max_steps must be >= 1")
        return self


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Diagnostics requested for a run."""

    quantities: tuple[str, ...] = ("energy", "mode_growth", "divergence_error")
    plugin_modules: tuple[str, ...] = ()
    plugin_entry_point_groups: tuple[str, ...] = ()
    mode: tuple[int, int] = (1, 1)
    fit_time_window: tuple[float, float] | None = None

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> DiagnosticsConfig:
        mapping = _known_keys(mapping, cls, "diagnostics")
        quantities = mapping.get("quantities", cls.quantities)
        fit_time_window = mapping.get("fit_time_window", cls.fit_time_window)
        return cls(
            quantities=tuple(str(item) for item in quantities),
            plugin_modules=tuple(
                str(item) for item in mapping.get("plugin_modules", cls.plugin_modules)
            ),
            plugin_entry_point_groups=tuple(
                str(item)
                for item in mapping.get(
                    "plugin_entry_point_groups",
                    cls.plugin_entry_point_groups,
                )
            ),
            mode=_tuple_from(
                mapping.get("mode", cls.mode),
                length=2,
                name="diagnostics.mode",
                cast=int,
            ),
            fit_time_window=(
                None
                if fit_time_window is None
                else _tuple_from(
                    fit_time_window,
                    length=2,
                    name="diagnostics.fit_time_window",
                    cast=float,
                )
            ),
        ).validated()

    def validated(self) -> DiagnosticsConfig:
        if not self.quantities:
            raise ValueError("diagnostics.quantities must not be empty")
        if len(set(self.quantities)) != len(self.quantities):
            raise ValueError("diagnostics.quantities entries must be unique")
        if len(set(self.plugin_modules)) != len(self.plugin_modules):
            raise ValueError("diagnostics.plugin_modules entries must be unique")
        if len(set(self.plugin_entry_point_groups)) != len(self.plugin_entry_point_groups):
            raise ValueError("diagnostics.plugin_entry_point_groups entries must be unique")
        if self.fit_time_window is not None and self.fit_time_window[1] <= self.fit_time_window[0]:
            raise ValueError("diagnostics.fit_time_window upper bound must exceed lower bound")
        return self


@dataclass(frozen=True)
class RunConfig:
    """Top-level MHX run configuration."""

    name: str = "linear_tearing_smoke"
    output_dir: Path = Path("outputs/linear_tearing_smoke")
    mesh: MeshConfig = field(default_factory=MeshConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> RunConfig:
        require_supported_api_version(context="RunConfig loader")
        if not isinstance(mapping, Mapping):
            raise ValueError(f"configuration must be a table, got {type(mapping).__name__}")
        mapping = _known_keys(mapping, cls, extra="api_version")
        if "api_version" in mapping:
            require_supported_api_version(str(mapping["api_version"]), context="RunConfig loader")
        return cls(
            name=str(mapping.get("name", cls.name)),
            output_dir=Path(mapping.get("output_dir", cls.output_dir)),
            mesh=MeshConfig.from_mapping(_section_mapping(mapping, "mesh")),
            time=TimeConfig.from_mapping(_section_mapping(mapping, "time")),
            physics=PhysicsConfig.from_mapping(_section_mapping(mapping, "physics")),
            numerics=NumericsConfig.from_mapping(_section_mapping(mapping, "numerics")),
            diagnostics=DiagnosticsConfig.from_mapping(_section_mapping(mapping, "diagnostics")),
        ).validated()

    def validated(self) -> RunConfig:
        """Check the settings that depend on more than one section."""
        three_dimensional = self.physics.model in ("mhd3d", "compressible")
        expected_dimensions = 3 if three_dimensional else 2
        if len(self.mesh.shape) != expected_dimensions:
            raise ValueError(
                f"physics.model {self.physics.model!r} needs a {expected_dimensions}-entry "
                f"mesh.shape, got {len(self.mesh.shape)}"
            )
        allowed = INTEGRATORS_3D if three_dimensional else INTEGRATORS_2D
        if self.numerics.time_integrator not in allowed:
            raise ValueError(
                f"numerics.time_integrator must be one of {', '.join(allowed)} for "
                f"physics.model {self.physics.model!r}, got {self.numerics.time_integrator!r}"
            )
        if self.physics.model not in MODELS_2D and not all(self.mesh.periodic):
            raise ValueError(f"physics.model {self.physics.model!r} needs a periodic mesh")
        return self

    def with_output_dir(self, output_dir: str | Path) -> RunConfig:
        """Return a copy with a different output directory."""
        return replace(self, output_dir=Path(output_dir))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible builtins."""
        require_supported_api_version(context="RunConfig serializer")
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        data["api_version"] = require_supported_api_version(context="RunConfig serializer")
        for section in ("mesh", "time", "physics", "numerics", "diagnostics"):
            for key, value in data[section].items():
                if isinstance(value, tuple):
                    data[section][key] = list(value)
        return data

    def to_toml(self) -> str:
        """Serialize a stable starter TOML representation."""
        data = self.to_dict()
        fit_time_window_line = (
            ""
            if data["diagnostics"]["fit_time_window"] is None
            else f"fit_time_window = {data['diagnostics']['fit_time_window']}\n"
        )
        device_count_line = (
            ""
            if data["numerics"]["device_count"] is None
            else f"device_count = {data['numerics']['device_count']}\n"
        )
        equilibrium_parameter_lines = ""
        if data["physics"]["equilibrium_parameters"]:
            equilibrium_parameter_lines += "\n[physics.equilibrium_parameters]\n"
            for key, value in sorted(data["physics"]["equilibrium_parameters"].items()):
                equilibrium_parameter_lines += f"{key} = {value}\n"
        term_parameter_lines = ""
        for term_name, parameters in sorted(data["physics"]["term_parameters"].items()):
            term_parameter_lines += f"\n[physics.term_parameters.{term_name}]\n"
            for key, value in sorted(parameters.items()):
                term_parameter_lines += f"{key} = {value}\n"
        return (
            f'name = {json.dumps(data["name"], ensure_ascii=False)}\n'
            f'output_dir = {json.dumps(data["output_dir"], ensure_ascii=False)}\n\n'
            "[mesh]\n"
            f"shape = {data['mesh']['shape']}\n"
            f"lower = {data['mesh']['lower']}\n"
            f"upper = {data['mesh']['upper']}\n"
            f"periodic = {str(data['mesh']['periodic']).lower()}\n\n"
            "[time]\n"
            f"t0 = {data['time']['t0']}\n"
            f"t1 = {data['time']['t1']}\n"
            f"dt = {data['time']['dt']}\n"
            f"save_every = {data['time']['save_every']}\n\n"
            "[physics]\n"
            f'model = "{data["physics"]["model"]}"\n'
            f'equilibrium = "{data["physics"]["equilibrium"]}"\n'
            f"resistivity = {data['physics']['resistivity']}\n"
            f"viscosity = {data['physics']['viscosity']}\n"
            f"guide_field = {data['physics']['guide_field']}\n"
            f"dissipation_order = {data['physics']['dissipation_order']}\n"
            f"sound_speed = {data['physics']['sound_speed']}\n"
            f"bulk_viscosity = {data['physics']['bulk_viscosity']}\n"
            f"plugin_modules = {data['physics']['plugin_modules']}\n"
            "plugin_entry_point_groups = "
            f"{data['physics']['plugin_entry_point_groups']}\n"
            f"rhs_terms = {data['physics']['rhs_terms']}\n\n"
            f"{equilibrium_parameter_lines}"
            f"{term_parameter_lines}"
            "[numerics]\n"
            f"spatial_method = \"{data['numerics']['spatial_method']}\"\n"
            f"dealiasing = \"{data['numerics']['dealiasing']}\"\n"
            f"time_integrator = \"{data['numerics']['time_integrator']}\"\n"
            f"linear_solver = \"{data['numerics']['linear_solver']}\"\n"
            f"nonlinear_solver = \"{data['numerics']['nonlinear_solver']}\"\n"
            f"preconditioner = \"{data['numerics']['preconditioner']}\"\n"
            f"rtol = {data['numerics']['rtol']}\n"
            f"atol = {data['numerics']['atol']}\n"
            f"linear_restart = {data['numerics']['linear_restart']}\n"
            f"linear_max_restarts = {data['numerics']['linear_max_restarts']}\n"
            f"nonlinear_max_steps = {data['numerics']['nonlinear_max_steps']}\n"
            f"enable_x64 = {str(data['numerics']['enable_x64']).lower()}\n"
            f"enable_jit = {str(data['numerics']['enable_jit']).lower()}\n"
            f"{device_count_line}\n"
            "[diagnostics]\n"
            f"quantities = {data['diagnostics']['quantities']}\n"
            f"plugin_modules = {data['diagnostics']['plugin_modules']}\n"
            "plugin_entry_point_groups = "
            f"{data['diagnostics']['plugin_entry_point_groups']}\n"
            f"mode = {data['diagnostics']['mode']}\n"
            f"{fit_time_window_line}"
        )


def load_config(path: str | Path) -> RunConfig:
    """Load a TOML file into a :class:`RunConfig`."""
    config_path = Path(path)
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    return RunConfig.from_mapping(data)

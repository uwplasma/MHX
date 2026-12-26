"""Configurable reduced-MHD equilibrium and initial-condition builders."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, ClassVar, Protocol

import jax.numpy as jnp

from mhx._checks import is_known, is_traced, nan_unless, require_positive
from mhx.grids import CartesianGrid
from mhx.state import ReducedMHDState


class Equilibrium(Protocol):
    """Stable protocol for reduced-MHD initial-condition builders."""

    name: ClassVar[str]
    description: ClassVar[str]

    def initial_state(self, grid: CartesianGrid) -> ReducedMHDState:
        """Return the initial reduced-MHD state on ``grid``."""


@dataclass(frozen=True)
class EquilibriumMetadata:
    """Serializable metadata for an equilibrium builder."""

    name: str
    description: str
    parameters: dict[str, float]


@dataclass(frozen=True)
class CosineTearingEquilibrium:
    r"""Periodic cosine current sheet with one seeded Fourier mode.

    The initial flux is ``ψ₀=cos(y)+ε cos(x)cos(y)`` after coordinate scaling.

    Args:
        perturbation_amplitude: Seed amplitude ``ε``.
    """

    perturbation_amplitude: float = 1.0e-3

    name: ClassVar[str] = "cosine_tearing"
    description: ClassVar[str] = "Periodic cosine current sheet with a small tearing perturbation."

    def initial_state(self, grid: CartesianGrid) -> ReducedMHDState:
        x, y = grid.mesh()
        length_x, length_y = grid.lengths
        psi_equilibrium = jnp.cos(2.0 * jnp.pi * y / length_y)
        perturbation = (
            self.perturbation_amplitude
            * jnp.cos(2.0 * jnp.pi * x / length_x)
            * jnp.cos(2.0 * jnp.pi * y / length_y)
        )
        omega = jnp.zeros_like(psi_equilibrium)
        return ReducedMHDState(psi=psi_equilibrium + perturbation, omega=omega)


def _log_two_cosh(argument):
    """Return ``log(2 cosh(argument))`` without the overflow of ``cosh``."""
    return jnp.logaddexp(argument, -argument)


@dataclass(frozen=True)
class PeriodicDoubleHarrisEquilibrium:
    r"""Periodic double-Harris current sheet with an optional tearing seed.

    The reconnecting field is

    ``B_y = A[tanh((x-L_x/4)/a) - tanh((x-3L_x/4)/a) - 1]``.

    The flux has zero mean. It is periodic to exponentially small boundary
    error when ``a << L_x``.

    Args:
        width: Current-sheet half-width ``a``.
        amplitude: Reconnecting-field scale ``A``.
        perturbation_amplitude: Seeded flux amplitude. Set it to zero for the
            unperturbed equilibrium.
        perturbation_mode: Fourier indices of the seed in ``(x, y)`` order.
    """

    width: float = 0.4
    amplitude: float = 1.0
    perturbation_amplitude: float = 0.0
    perturbation_mode: tuple[int, int] = (0, 1)

    name: ClassVar[str] = "periodic_double_harris"
    description: ClassVar[str] = "Periodic double-Harris current sheet with optional seed."

    def initial_state(self, grid: CartesianGrid) -> ReducedMHDState:
        require_positive("width must be positive", self.width)
        if is_known(self.amplitude) and self.amplitude == 0.0:
            raise ValueError("amplitude must be nonzero")
        x, y = grid.mesh()
        length_x, length_y = grid.lengths
        sheet_left = 0.25 * length_x
        sheet_right = 0.75 * length_x
        flux = (
            self.amplitude
            * self.width
            * (
                _log_two_cosh((x - sheet_left) / self.width)
                - _log_two_cosh((x - sheet_right) / self.width)
            )
            - self.amplitude * x
        )
        flux = flux - jnp.mean(flux)
        if not is_known(self.perturbation_amplitude) or self.perturbation_amplitude != 0.0:
            mode_x, mode_y = self.perturbation_mode
            perturbation = (
                self.perturbation_amplitude
                * jnp.cos(2.0 * jnp.pi * mode_x * x / length_x)
                * jnp.cos(2.0 * jnp.pi * mode_y * y / length_y)
            )
            flux = flux + perturbation
        if is_traced((self.width, self.amplitude)):
            flux = nan_unless((self.width > 0.0) & (self.amplitude != 0.0), flux)
        return ReducedMHDState(psi=flux, omega=jnp.zeros_like(flux))


@dataclass(frozen=True)
class OrszagTangEquilibrium:
    r"""Incompressible reduced-MHD Orszag--Tang vortex.

    The stream and flux functions are ``phi = cos(x) + cos(y)`` and
    ``psi = cos(y) + 0.5 cos(2x)``. With the MHX convention
    ``B_perp=(psi_y, -psi_x)`` and ``v_perp=(phi_y, -phi_x)``, this gives the
    classic 2-D large-scale vortex ``v=(-sin y, sin x)``, ``B=(-sin y, sin 2x)``.

    These formulas hold on the ``2 pi`` box. On any other box the coordinates
    are scaled to it, and ``v`` and ``B`` keep the same values.
    """

    name: ClassVar[str] = "orszag_tang"
    description: ClassVar[str] = "Incompressible reduced-MHD Orszag--Tang vortex."

    def initial_state(self, grid: CartesianGrid) -> ReducedMHDState:
        x, y = grid.mesh()
        kx, ky = (2.0 * jnp.pi / length for length in grid.lengths)
        psi = jnp.cos(ky * y) / ky + 0.5 * jnp.cos(2.0 * kx * x) / kx
        omega = -kx * jnp.cos(kx * x) - ky * jnp.cos(ky * y)
        return ReducedMHDState(psi=psi, omega=omega)


@dataclass(frozen=True)
class ZeroEquilibrium:
    """Zero-field reduced-MHD initial condition for plugin/unit tests."""

    name: ClassVar[str] = "zero"
    description: ClassVar[str] = "Zero magnetic flux and zero vorticity."

    def initial_state(self, grid: CartesianGrid) -> ReducedMHDState:
        zeros = jnp.zeros(grid.shape)
        return ReducedMHDState(psi=zeros, omega=zeros)


EquilibriumFactory = Callable[[Mapping[str, Any]], Equilibrium]


class EquilibriumRegistry:
    """Registry for named reduced-MHD equilibrium builders."""

    def __init__(self) -> None:
        self._factories: dict[str, EquilibriumFactory] = {}

    def register(self, name: str, factory: EquilibriumFactory) -> None:
        """Register a factory under a stable equilibrium name."""
        if not name:
            raise ValueError("equilibrium name must be non-empty")
        self._factories[name] = factory

    def create(self, name: str, parameters: Mapping[str, Any] | None = None) -> Equilibrium:
        """Create an equilibrium from a registered factory."""
        if name not in self._factories:
            known = ", ".join(sorted(self._factories))
            raise KeyError(f"unknown equilibrium {name!r}; known equilibria: {known}")
        return self._factories[name](parameters or {})

    def names(self) -> tuple[str, ...]:
        """Return registered equilibrium names in deterministic order."""
        return tuple(sorted(self._factories))

    def metadata(self) -> tuple[EquilibriumMetadata, ...]:
        """Return metadata for all registered equilibria."""
        items = []
        for name in self.names():
            equilibrium = self.create(name)
            items.append(
                EquilibriumMetadata(
                    name=name,
                    description=_equilibrium_description(equilibrium),
                    parameters=_equilibrium_parameters(equilibrium),
                )
            )
        return tuple(items)


def default_equilibrium_registry() -> EquilibriumRegistry:
    """Return the built-in reduced-MHD equilibrium registry."""
    registry = EquilibriumRegistry()
    registry.register("cosine_tearing", _cosine_tearing_factory)
    registry.register("periodic_double_harris", _periodic_double_harris_factory)
    registry.register("orszag_tang", _dataclass_factory(OrszagTangEquilibrium))
    registry.register("zero", _zero_factory)
    # Three-dimensional builders return (v, b) fields instead of a reduced state.
    from mhx.physics import equilibria3d

    for cls in (
        equilibria3d.SingleModeEquilibrium,
        equilibria3d.CircularlyPolarizedAlfvenEquilibrium,
        equilibria3d.AlfvenWaveCollisionEquilibrium,
        equilibria3d.OrszagTang3DEquilibrium,
        equilibria3d.ABCFlowEquilibrium,
        equilibria3d.TaylorGreenEquilibrium,
        equilibria3d.TaylorGreenAlternativeEquilibrium,
        equilibria3d.TaylorGreenConductingEquilibrium,
    ):
        registry.register(cls.name, _dataclass_factory(cls))
    return registry


def build_equilibrium(
    name: str,
    parameters: Mapping[str, Any] | None = None,
    *,
    registry: EquilibriumRegistry | None = None,
) -> Equilibrium:
    """Build a configured equilibrium by name."""
    active_registry = registry or default_equilibrium_registry()
    return active_registry.create(name, parameters)


def _cosine_tearing_factory(parameters: Mapping[str, Any]) -> CosineTearingEquilibrium:
    return CosineTearingEquilibrium(
        perturbation_amplitude=float(parameters.get("perturbation_amplitude", 1.0e-3))
    )


def _periodic_double_harris_factory(
    parameters: Mapping[str, Any],
) -> PeriodicDoubleHarrisEquilibrium:
    mode = parameters.get(
        "perturbation_mode",
        (
            parameters.get("perturbation_mode_x", 0),
            parameters.get("perturbation_mode_y", 1),
        ),
    )
    return PeriodicDoubleHarrisEquilibrium(
        width=float(parameters.get("width", 0.4)),
        amplitude=float(parameters.get("amplitude", 1.0)),
        perturbation_amplitude=float(parameters.get("perturbation_amplitude", 0.0)),
        perturbation_mode=tuple(int(item) for item in mode),
    )


def _zero_factory(parameters: Mapping[str, Any]) -> ZeroEquilibrium:
    del parameters
    return ZeroEquilibrium()


def _coerce_like(default: Any, value: Any, *, name: str) -> Any:
    """Cast a TOML value to the type of the dataclass field default."""
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise ValueError(f"equilibrium parameter {name!r} must be a list")
        element = type(default[0]) if default else float
        return tuple(element(item) for item in value)
    return value


def _dataclass_factory(cls: type) -> Callable[[Mapping[str, Any]], Any]:
    """Build a registry factory that maps a parameter table onto dataclass fields."""
    known = {item.name: item for item in fields(cls)}

    def factory(parameters: Mapping[str, Any]) -> Any:
        unknown = sorted(set(parameters) - set(known))
        if unknown:
            raise ValueError(
                f"unknown parameters for equilibrium {cls.name!r}: {', '.join(unknown)}; "
                f"known parameters: {', '.join(sorted(known)) or 'none'}"
            )
        kwargs = {
            key: _coerce_like(known[key].default, value, name=key)
            for key, value in parameters.items()
        }
        return cls(**kwargs)

    return factory


def _equilibrium_description(equilibrium: Any) -> str:
    description = getattr(equilibrium, "description", None)
    if description:
        return str(description)
    lines = (type(equilibrium).__doc__ or "").strip().splitlines()
    return lines[0].strip() if lines else type(equilibrium).__name__


def _equilibrium_parameters(equilibrium: Equilibrium) -> dict[str, float]:
    if isinstance(equilibrium, CosineTearingEquilibrium):
        return {"perturbation_amplitude": equilibrium.perturbation_amplitude}
    if isinstance(equilibrium, PeriodicDoubleHarrisEquilibrium):
        return {
            "width": equilibrium.width,
            "amplitude": equilibrium.amplitude,
            "perturbation_amplitude": equilibrium.perturbation_amplitude,
            "perturbation_mode_x": float(equilibrium.perturbation_mode[0]),
            "perturbation_mode_y": float(equilibrium.perturbation_mode[1]),
        }
    if is_dataclass(equilibrium):
        return {
            item.name: float(getattr(equilibrium, item.name))
            for item in fields(equilibrium)
            if isinstance(getattr(equilibrium, item.name), (int, float))
            and not isinstance(getattr(equilibrium, item.name), bool)
        }
    return {}

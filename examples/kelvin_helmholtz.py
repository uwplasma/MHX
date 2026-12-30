"""Differentiable Kelvin--Helmholtz benchmark helpers.

Re-exports the incompressible and smooth low-Mach compressible-MHD
Kelvin--Helmholtz helpers and gated validation routines implemented in
:mod:`mhx.benchmarks.kelvin_helmholtz`.
"""

from __future__ import annotations

from mhx.benchmarks.kelvin_helmholtz import (
    KELVIN_HELMHOLTZ_VALIDATION_SCHEMA,
    CompressibleKelvinHelmholtzConfig,
    CompressibleKelvinHelmholtzRunResult,
    CompressibleMHDParams,
    CompressibleMHDPrimitive,
    CompressibleMHDState,
    CompressibleMHDTrajectory,
    KelvinHelmholtzConfig,
    KelvinHelmholtzRunResult,
    KelvinHelmholtzValidationResult,
    compressible_kelvin_helmholtz_dye_entropy,
    compressible_kelvin_helmholtz_grid,
    compressible_kelvin_helmholtz_initial_state,
    compressible_mhd_fluxes,
    compressible_mhd_rhs,
    conservative_from_primitive,
    dye_entropy,
    primitive_from_conservative,
    run_compressible_kelvin_helmholtz,
    run_kelvin_helmholtz_dye,
    run_kelvin_helmholtz_validation,
    uniform_compressible_mhd_state,
    write_kelvin_helmholtz_validation,
)

__all__ = [
    "KELVIN_HELMHOLTZ_VALIDATION_SCHEMA",
    "CompressibleKelvinHelmholtzConfig",
    "CompressibleKelvinHelmholtzRunResult",
    "CompressibleMHDParams",
    "CompressibleMHDPrimitive",
    "CompressibleMHDState",
    "CompressibleMHDTrajectory",
    "KelvinHelmholtzConfig",
    "KelvinHelmholtzRunResult",
    "KelvinHelmholtzValidationResult",
    "compressible_kelvin_helmholtz_dye_entropy",
    "compressible_kelvin_helmholtz_grid",
    "compressible_kelvin_helmholtz_initial_state",
    "compressible_mhd_fluxes",
    "compressible_mhd_rhs",
    "conservative_from_primitive",
    "dye_entropy",
    "primitive_from_conservative",
    "run_compressible_kelvin_helmholtz",
    "run_kelvin_helmholtz_dye",
    "run_kelvin_helmholtz_validation",
    "uniform_compressible_mhd_state",
    "write_kelvin_helmholtz_validation",
]

"""Optional heat-equation coupling for the JAX TDGL solver (THERMAL_ROADMAP.md)."""

from .coupling import ThermalCoupling, load_schedule, thermal_coupling
from .deposits import AthermalCloud, deposits_from_physical, deposits_to_load
from .twotemp import (
    TwoTempCoupling, TwoTempParameters, from_one_temperature, run_twotemp, twotemp_coupling,
    twotemp_energy, twotemp_step_arrays,
)
from .detector import (
    belt_measure, section_labels, section_means, soft_trigger_time, trigger_margin,
)
from .material import (
    VACUUM, ThermalMaterial, thermal_laplacian, thermal_laplacian_data, thermal_parameters,
)
from .model import (
    GaussianHotspot,
    InitialHotspot,
    ThermalParameters,
    epsilon_from_theta,
    heat_step,
    joule_power_density,
    run_heat,
    thermal_energy,
)

__all__ = [
    "ThermalParameters",
    "GaussianHotspot",
    "InitialHotspot",
    "epsilon_from_theta",
    "heat_step",
    "joule_power_density",
    "run_heat",
    "thermal_energy",
    "ThermalCoupling",
    "thermal_coupling",
    "load_schedule",
    "ThermalMaterial",
    "VACUUM",
    "thermal_laplacian",
    "thermal_laplacian_data",
    "thermal_parameters",
    "deposits_to_load",
    "AthermalCloud",
    "deposits_from_physical",
    "section_labels",
    "section_means",
    "belt_measure",
    "trigger_margin",
    "soft_trigger_time",
    "TwoTempParameters",
    "from_one_temperature",
    "run_twotemp",
    "twotemp_energy",
    "twotemp_step_arrays",
    "TwoTempCoupling",
    "twotemp_coupling",
]

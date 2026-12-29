"""verifiers (v1) environment for ProlifOT-Gym.

    vf-run prolifot-forecast-env ...   (taskset id = this module)
"""
from .taskset import ForecastTaskset

__all__ = ["ForecastTaskset"]

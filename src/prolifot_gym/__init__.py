"""prolifot-gym: an agentic forecasting environment for bioreactor runs.

Procedural runs with known ground truth, tools that expose measurements and
forecasting models (including ProlifOT), a verifiable reward, baselines, an
OpenAI-compatible agent loop, and trace inspection with failure attribution.
"""
from .env import SYSTEM_PROMPT, TOOLS, Episode
from .models import MODELS
from .scoring import score
from .sim import REGIMES, make_run

__version__ = "0.1.0"
__all__ = ["Episode", "MODELS", "REGIMES", "SYSTEM_PROMPT", "TOOLS", "make_run", "score"]

"""Fit the scripted agent's interval inflation on calibration seeds 100-299.

Evaluation uses seeds 0-99, so the factor never sees them. For each calibration
run we record how many interval half-widths (in log space) the truth lies from the
median; the 80th percentile of that ratio is the inflation that would give 80%
coverage on the calibration set.

    python experiments/calibrate.py
"""
import math

import numpy as np

from prolifot_gym import Episode
from prolifot_gym.agent import ScriptedAgent

ratios = []
for seed in range(100, 300):
    rec = ScriptedAgent().run(Episode(seed))
    sub, y = rec["submission"], rec["truth"]["N_final"]
    m, v = math.log(sub["median"]), math.log(y)
    half = (math.log(sub["hi"]) - m) if v >= m else (m - math.log(sub["lo"]))
    ratios.append(abs(v - m) / max(half, 1e-9))
ratios = np.array(ratios)
print(f"coverage before: {np.mean(ratios <= 1):.0%}")
print(f"inflation for 80% coverage: {np.quantile(ratios, 0.8):.2f}")

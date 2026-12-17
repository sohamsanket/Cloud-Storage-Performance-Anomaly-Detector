"""Score each reading against the forest and its preceding half hour."""

import numpy as np
import pandas as pd

from feature_engineering import FEATURES, WINDOW

# Minimum scales in each metric's native units prevent tiny fluctuations
# in a quiet window from producing extreme standardized values.
SCALE_FLOORS = pd.Series(dict(latency_ms=0.5, iops=700, throughput_mbps=250,
                             cpu_percent=5, queue_depth=3))
THRESHOLD = 5.0


def rolling_z(rows):
    values = rows[list(SCALE_FLOORS.index)]
    history = values.shift(1).rolling(WINDOW)
    scale = history.std().clip(lower=SCALE_FLOORS, axis=1)
    return (values - history.mean()) / scale


def score_readings(model, rows, index):
    deviations = rolling_z(rows).loc[index]
    forest = -model.decision_function(rows.loc[index, FEATURES])
    # A bounded margin keeps the alert boundary at zero for both detectors.
    margin = deviations.abs().max(axis=1) - THRESHOLD
    return pd.DataFrame({
        "forest": forest,
        "rolling_z": margin,
        "hybrid": np.maximum(forest, 0.1 * np.tanh(margin)),
    }, index=index)


def explain_alerts(model, rows, scores, training):
    """Report threshold crossings and the most influential forest input."""
    reasons = pd.Series("", index=scores.index)
    deviations = rolling_z(rows).loc[scores.index]
    for metric in deviations:
        z = deviations[metric]
        hit = z.abs() > THRESHOLD
        if not hit.any():
            continue
        reasons.loc[hit] += metric + " z=" + z[hit].map("{:+.1f}".format) + " "
    alerts = scores.index[scores.forest > 0]
    if len(alerts):
        inputs = rows.loc[alerts, FEATURES]
        effects = pd.DataFrame(index=alerts)
        for feature in FEATURES:
            changed = inputs.copy()
            changed[feature] = training[feature].median()
            effects[feature] = scores.loc[alerts, "forest"] + model.decision_function(changed)
        strongest = effects.idxmax(axis=1).where(effects.max(axis=1) > 0, "combined features")
        reasons.loc[alerts] += "Forest: " + strongest
    return reasons.str.strip()

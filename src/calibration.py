import numpy as np


def calibrate(scores, map_values):
    scores = np.asarray(scores, dtype=float)
    values = np.asarray(map_values, dtype=float)
    if len(scores) < 10 or not np.isfinite(scores).all() or not np.isfinite(values).all():
        raise ValueError("Calibration requires >=10 finite normal validation scores")
    return dict(pass_threshold=float(np.quantile(scores, .95)),
                reject_threshold=float(np.quantile(scores, .99)),
                heatmap_scale=max(float(np.quantile(values, .995)), 1e-8),
                validation_count=len(scores), policy="normal-validation-q95-q99")


def decide(score, calibration):
    if not np.isfinite(score):
        raise ValueError("Nonfinite anomaly score")
    if score <= calibration["pass_threshold"]:
        return "pass"
    if score <= calibration["reject_threshold"]:
        return "review"
    return "reject"

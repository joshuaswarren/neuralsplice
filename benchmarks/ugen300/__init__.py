"""USB Hailo-10H benchmarks. Invoke from the checkout with python -m benchmarks.ugen300."""

import numpy as np


def paired_ratio(ratios):
    """Geometric mean and two-sided 95% bootstrap interval over independent pairs."""
    logs = np.log(ratios)
    if not np.isfinite(logs).all() or not len(logs):
        raise ValueError('need finite positive throughput ratios')
    interval = None
    if len(logs) >= 6:
        means = np.random.default_rng(300).choice(logs, size=(10000, len(logs))).mean(axis=1)
        interval = np.exp(np.percentile(means, [2.5, 97.5])).tolist()
    return float(np.exp(logs.mean())), interval

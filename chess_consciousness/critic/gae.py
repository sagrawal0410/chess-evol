"""Same-team TD residuals and GAE against a frozen critic. Pure numpy."""
from __future__ import annotations

import numpy as np


def compute_gae(values, next_values, rewards, terminated, segment_end, gamma, lam):
    """Advantages for consecutive decisions of one team in one game.

    delta_t = r_t + gamma * (1 - terminated_t) * V(s_{t+1}) - V(s_t)
    A_t     = delta_t + gamma * lam * continue_t * A_{t+1}

    `continue_t` is 0 on termination or at a segment end. An unfinished segment
    end still bootstraps through its own delta.
    """
    values, next_values, rewards = (
        np.asarray(x, dtype=np.float64) for x in (values, next_values, rewards)
    )
    terminated = np.asarray(terminated, dtype=bool)
    stop = terminated | np.asarray(segment_end, dtype=bool)
    if len(values) and not stop[-1]:
        raise ValueError("the last decision must terminate or end its segment")
    deltas = rewards + gamma * np.where(terminated, 0.0, next_values) - values
    advantages = np.zeros_like(deltas)
    running = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        running = deltas[t] + (0.0 if stop[t] else gamma * lam * running)
        advantages[t] = running
    return advantages, deltas


def normalize_advantages(advantages, min_batch: int = 4, eps: float = 1e-8):
    """Normalize over unique team decisions (before any per-agent copying).

    Returns (normalized, mean, std, applied). Tiny or degenerate batches pass
    through unchanged.
    """
    a = np.asarray(advantages, dtype=np.float64)
    mean = float(a.mean()) if len(a) else 0.0
    std = float(a.std()) if len(a) else 0.0
    if len(a) < min_batch or std < 1e-6:
        return a.copy(), mean, std, False
    return (a - mean) / (std + eps), mean, std, True

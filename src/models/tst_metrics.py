"""
Three-way scoring for Test predictions (test_match_win_predictor_plan.md, Phases 4 and 7).

Classes are ordered: 0 = side A wins, 1 = draw, 2 = side B wins. Each function returns one value
per row, so results can be compared match by match.
"""
import math

import numpy as np

N_CLASSES = 3


def _one_hot(y) -> np.ndarray:
    return np.eye(N_CLASSES)[np.asarray(y, dtype=int)]


def brier_rows(p, y) -> np.ndarray:
    """Multi-class Brier: squared error summed over the 3 classes (0 is perfect, 2 is worst)."""
    return ((np.asarray(p, float) - _one_hot(y)) ** 2).sum(axis=1)


def log_loss_rows(p, y, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1.0)
    return -np.log(p[np.arange(len(p)), np.asarray(y, dtype=int)])


def rps_rows(p, y) -> np.ndarray:
    """Ranked probability score. A draw sits between the two wins, so calling a win a draw is
    penalised less than calling it a loss."""
    diff = np.cumsum(np.asarray(p, float) - _one_hot(y), axis=1)[:, :-1]
    return (diff ** 2).sum(axis=1) / (N_CLASSES - 1)


def paired_t(worse, better) -> float:
    """Positive means `better` really has the lower loss."""
    d = np.asarray(worse, float) - np.asarray(better, float)
    sd = d.std(ddof=1)
    return float(d.mean() / (sd / math.sqrt(len(d)))) if sd > 0 else 0.0


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 42) -> tuple:
    """95% interval for the mean, resampling matches (pass one value per match)."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

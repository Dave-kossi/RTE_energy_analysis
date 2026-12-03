"""Métriques d'évaluation des prévisions ponctuelles et probabilistes."""
from __future__ import annotations

import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(100 * np.mean(np.abs(y - p) / np.abs(y)))


def pinball(y, p, q):
    """Perte quantile : pénalise asymétriquement la sur- et la sous-prévision."""
    diff = np.asarray(y) - np.asarray(p)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y, low, high):
    """Part des observations dans l'intervalle (cible : 80 % pour [q10, q90])."""
    y = np.asarray(y)
    return float(100 * np.mean((y >= np.asarray(low)) & (y <= np.asarray(high))))


def mean_width(low, high):
    return float(np.mean(np.asarray(high) - np.asarray(low)))

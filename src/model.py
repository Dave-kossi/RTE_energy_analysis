"""
Modèles LightGBM quantiles (10 %, 50 %, 90 %) pour une prévision J+1 avec intervalle.

Un modèle par quantile, entraîné avec la perte pinball. La médiane (q50) sert de
prévision ponctuelle ; [q10, q90] forme un intervalle de prédiction nominal de 80 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .features import FEATURES, TARGET

QUANTILES = (0.1, 0.5, 0.9)

DEFAULT_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)


def train_quantile_models(train: pd.DataFrame, params: dict | None = None) -> dict:
    """Entraîne un LGBMRegressor par quantile sur les lignes où la cible est connue."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    data = train.dropna(subset=[TARGET])
    X, y = data[FEATURES], data[TARGET]
    models = {}
    for q in QUANTILES:
        model = LGBMRegressor(objective="quantile", alpha=q, **params)
        model.fit(X, y)
        models[q] = model
    return models


def predict_quantiles(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Prédit q10/q50/q90 et réordonne chaque ligne pour éviter les quantiles croisés."""
    raw = np.column_stack([models[q].predict(X[FEATURES]) for q in QUANTILES])
    raw.sort(axis=1)
    return pd.DataFrame(raw, index=X.index, columns=["q10", "q50", "q90"])


def train_calibrated(train: pd.DataFrame, cal_days: int = 28, alpha: float = 0.2,
                     params: dict | None = None) -> dict:
    """
    Régression quantile conforme (CQR, Romano et al. 2019).

    1. Entraîne les modèles sans les `cal_days` derniers jours.
    2. Sur ces jours mis de côté, calcule le score de non-conformité
       E = max(q10 - y, y - q90) : de combien l'intervalle a « raté » la valeur.
    3. Retient le quantile (1 - alpha) de E, noté `correction`, et élargit
       l'intervalle de cette valeur : la couverture visée (80 %) est alors
       garantie en moyenne si les données restent échangeables.
    """
    data = train.dropna(subset=[TARGET])
    cutoff = data.index.max() - pd.Timedelta(days=cal_days)
    fit, cal = data[data.index <= cutoff], data[data.index > cutoff]
    models = train_quantile_models(fit, params)
    pred = predict_quantiles(models, cal)
    scores = np.maximum(pred["q10"] - cal[TARGET], cal[TARGET] - pred["q90"])
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    models["correction"] = float(np.quantile(scores, level))
    return models


def predict_calibrated(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Applique la correction conforme à l'intervalle ; la médiane n'est pas modifiée."""
    pred = predict_quantiles(models, X)
    c = models.get("correction", 0.0)
    pred["q10"] -= c
    pred["q90"] += c
    return pred


def feature_importance(models: dict) -> pd.Series:
    """Importance (gain) du modèle médian, normalisée en %."""
    booster = models[0.5].booster_
    gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    return (100 * gain / gain.sum()).sort_values(ascending=False)

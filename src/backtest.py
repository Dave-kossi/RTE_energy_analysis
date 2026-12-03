"""
Backtest à origine glissante (rolling origin) et prévision opérationnelle J+1.

Pour chaque jour testé D+1 : le modèle n'est entraîné que sur des données antérieures
à 00:00 local de D+1, puis prévoit les 24 heures de D+1. On compare à trois références :
- persistance J-1  : même heure la veille ;
- naïf saisonnier J-7 : même heure, même jour la semaine précédente ;
- prévision J-1 publiée par RTE (si présente ; elle utilise la météo, pas nous).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .data import TZ
from .features import FEATURES, TARGET, guard_leakage, local_day_mask, make_features
from .model import predict_calibrated, train_calibrated, train_quantile_models


def emission_time(day) -> pd.Timestamp:
    """00:00 heure locale du jour prévu, exprimé en UTC."""
    return pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")


def complete_local_days(index_utc: pd.DatetimeIndex) -> list:
    """Journées locales entièrement observées (23, 24 ou 25 h selon le changement d'heure)."""
    local = index_utc.tz_convert(TZ)
    counts = pd.Series(1, index=local).groupby(local.date).count()
    expected = {
        d: int((emission_time(d + pd.Timedelta(days=1)) - emission_time(d)) / pd.Timedelta(hours=1))
        for d in counts.index
    }
    return [d for d, n in counts.items() if n == expected[d]]


def rolling_backtest(
    hourly: pd.DataFrame,
    n_days: int = 28,
    retrain_every: int = 7,
    min_train_days: int = 120,
    params: dict | None = None,
    calibrate: bool = True,
) -> pd.DataFrame:
    """
    Évalue le modèle sur les `n_days` dernières journées complètes.

    Le modèle est réentraîné tous les `retrain_every` jours ; entre deux réentraînements,
    on réutilise le dernier modèle (plus ancien, donc sans fuite d'information).
    """
    feats = make_features(hourly)
    days = complete_local_days(hourly.index)
    test_days = days[-n_days:]
    if len(days) - n_days < min_train_days:
        raise ValueError(
            f"Historique trop court : {len(days)} jours complets, "
            f"il en faut au moins {min_train_days + n_days}."
        )

    rows, models = [], None
    for i, day in enumerate(test_days):
        t0 = emission_time(day)
        if models is None or i % retrain_every == 0:
            past = feats[feats.index < t0]
            models = train_calibrated(past, params=params) if calibrate else train_quantile_models(past, params)
        mask = local_day_mask(feats.index, day)
        X_day = guard_leakage(feats.loc[mask, FEATURES], t0)
        pred = predict_calibrated(models, X_day)
        pred["reel"] = feats.loc[mask, TARGET]
        pred["persistance_j1"] = feats.loc[mask, "lag_24"]
        pred["naif_j7"] = feats.loc[mask, "lag_168"]
        if "prevision_j1" in hourly.columns:
            pred["rte_j1"] = hourly["prevision_j1"].reindex(pred.index)
        pred["jour"] = day
        rows.append(pred)
    return pd.concat(rows)


def score_table(bt: pd.DataFrame) -> pd.DataFrame:
    """Tableau comparatif : modèle vs références, sur les mêmes heures."""
    candidates = {
        "LightGBM quantile (q50)": "q50",
        "Persistance J-1": "persistance_j1",
        "Naïf saisonnier J-7": "naif_j7",
        "Prévision J-1 RTE (avec météo)": "rte_j1",
    }
    out = []
    for name, col in candidates.items():
        if col not in bt.columns or bt[col].isna().all():
            continue
        d = bt[["reel", col]].dropna()
        out.append({
            "Modèle": name,
            "MAE (MW)": M.mae(d["reel"], d[col]),
            "RMSE (MW)": M.rmse(d["reel"], d[col]),
            "MAPE (%)": M.mape(d["reel"], d[col]),
        })
    return pd.DataFrame(out).set_index("Modèle")


def interval_scores(bt: pd.DataFrame) -> dict:
    """Qualité de l'intervalle 80 % : couverture, largeur, pertes pinball."""
    return {
        "Couverture [q10, q90] (%)": M.coverage(bt["reel"], bt["q10"], bt["q90"]),
        "Largeur moyenne (MW)": M.mean_width(bt["q10"], bt["q90"]),
        "Pinball q10": M.pinball(bt["reel"], bt["q10"], 0.1),
        "Pinball q50": M.pinball(bt["reel"], bt["q50"], 0.5),
        "Pinball q90": M.pinball(bt["reel"], bt["q90"], 0.9),
    }


def forecast_next_day(hourly: pd.DataFrame, params: dict | None = None, calibrate: bool = True):
    """
    Prévision opérationnelle : journée qui suit la dernière journée complète observée.

    Les observations partielles de cette journée cible sont ignorées, pour rester dans
    les conditions exactes d'une prévision émise à minuit.
    """
    days = complete_local_days(hourly.index)
    if not days:
        raise ValueError("Aucune journée complète dans les données.")
    target_day = days[-1] + pd.Timedelta(days=1)
    t0 = emission_time(target_day)
    t1 = emission_time(target_day + pd.Timedelta(days=1))

    history = hourly[hourly.index < t0]
    future_index = pd.date_range(t0, t1, freq="h", inclusive="left", tz="UTC")
    extended = pd.concat([history, pd.DataFrame(index=future_index)])
    extended[TARGET] = extended[TARGET].astype(float)

    feats = make_features(extended)
    past = feats[feats.index < t0]
    models = train_calibrated(past, params=params) if calibrate else train_quantile_models(past, params)
    X_future = guard_leakage(feats.loc[future_index, FEATURES], t0)
    pred = predict_calibrated(models, X_future)
    if "prevision_j1" in hourly.columns:
        pred["rte_j1"] = hourly["prevision_j1"].reindex(future_index)
    return target_day, pred, models

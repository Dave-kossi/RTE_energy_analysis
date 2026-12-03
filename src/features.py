"""
Variables explicatives pour la prévision J+1 de la consommation horaire.

Règle anti-fuite : la prévision du jour D+1 est émise à 00:00 (heure locale) de D+1,
quand toute la journée D est connue. Toutes les variables issues de la cible sont donc
décalées d'au moins 24 h : pour l'heure h de D+1, le retard de 24 h pointe sur l'heure h
de D, déjà observée. Aucune variable ne lit une valeur postérieure à l'émission.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import holidays

from .data import TZ

TARGET = "consommation"
MIN_LAG = 24  # heures ; tout retard plus court créerait une fuite d'information

LAGS = [24, 48, 72, 168, 336]

FEATURES = [
    "heure", "jour_semaine", "mois", "week_end", "ferie", "veille_ou_lendemain_ferie",
    "doy_sin", "doy_cos",
    *[f"lag_{l}" for l in LAGS],
    "moy_24h_j1", "moy_168h_j1", "min_24h_j1", "max_24h_j1",
]


def calendar_features(index_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Variables calendaires calculées en heure locale française."""
    local = index_utc.tz_convert(TZ)
    years = range(local.year.min() - 1, local.year.max() + 2)
    fr_holidays = holidays.France(years=years)
    dates = pd.Series(local.date, index=index_utc)
    is_holiday = dates.map(lambda d: d in fr_holidays).astype(int)
    near = dates.map(
        lambda d: (d - pd.Timedelta(days=1)) in fr_holidays or (d + pd.Timedelta(days=1)) in fr_holidays
    ).astype(int)
    doy = local.dayofyear.to_numpy()
    return pd.DataFrame(
        {
            "heure": local.hour,
            "jour_semaine": local.dayofweek,
            "mois": local.month,
            "week_end": (local.dayofweek >= 5).astype(int),
            "ferie": is_holiday.to_numpy(),
            "veille_ou_lendemain_ferie": near.to_numpy(),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=index_utc,
    )


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit la matrice X (+ la cible) sur un index horaire UTC régulier.

    `df` doit contenir la colonne `consommation` ; les lignes futures (à prévoir)
    peuvent avoir une cible NaN, leurs variables restent calculables grâce aux retards.
    """
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    y = df[TARGET].reindex(full_index)

    feats = calendar_features(full_index)
    for lag in LAGS:
        feats[f"lag_{lag}"] = y.shift(lag)

    y_j1 = y.shift(MIN_LAG)  # dernière information disponible à l'émission
    feats["moy_24h_j1"] = y_j1.rolling(24, min_periods=18).mean()
    feats["moy_168h_j1"] = y_j1.rolling(168, min_periods=120).mean()
    feats["min_24h_j1"] = y_j1.rolling(24, min_periods=18).min()
    feats["max_24h_j1"] = y_j1.rolling(24, min_periods=18).max()

    feats[TARGET] = y
    return feats


def guard_leakage(X: pd.DataFrame, emission_utc: pd.Timestamp) -> pd.DataFrame:
    """
    Met à NaN toute variable qui lirait une valeur postérieure à l'instant d'émission.

    Cas couvert : la journée de 25 h du passage à l'heure d'hiver, où le retard de 24 h
    de la dernière heure tombe déjà dans la journée à prévoir. LightGBM gère les NaN.
    """
    X = X.copy()
    idx = X.index
    for lag in LAGS:
        X.loc[idx - pd.Timedelta(hours=lag) >= emission_utc, f"lag_{lag}"] = np.nan
    rolling_cols = ["moy_24h_j1", "moy_168h_j1", "min_24h_j1", "max_24h_j1"]
    X.loc[idx - pd.Timedelta(hours=MIN_LAG) >= emission_utc, rolling_cols] = np.nan
    return X


def local_day_mask(index_utc: pd.DatetimeIndex, day) -> np.ndarray:
    """Masque des heures UTC appartenant à la journée locale `day` (23, 24 ou 25 h)."""
    return np.asarray(index_utc.tz_convert(TZ).date == pd.Timestamp(day).date())

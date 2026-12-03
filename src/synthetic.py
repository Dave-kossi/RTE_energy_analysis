"""
Données synthétiques au profil proche de la consommation française (tests et mode hors ligne).

Elles ne remplacent pas les données RTE : elles servent à vérifier le pipeline
quand l'API n'est pas joignable. L'interface les signale clairement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import holidays

from .data import TZ


def make_synthetic(start="2024-01-01", end="2026-12-01", seed=42, anomalies=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    local = idx.tz_convert(TZ)
    doy, hour, dow = local.dayofyear.to_numpy(), local.hour.to_numpy(), local.dayofweek.to_numpy()

    annual = 12000 * np.cos(2 * np.pi * (doy - 15) / 365.25)          # pic en janvier
    daily = 5000 * np.sin(2 * np.pi * (hour - 6) / 24) + 2500 * np.exp(-((hour - 19) ** 2) / 4)
    weekly = np.where(dow >= 5, -6000, 0) + np.where(dow == 0, -1000, 0)
    fr = holidays.France(years=range(local.year.min(), local.year.max() + 1))
    holiday = np.array([-7000 if d in fr else 0 for d in local.date])

    # Composante « météo » autocorrélée (AR(1)) : imprévisible sans données météo.
    weather = np.zeros(len(idx))
    for t in range(1, len(idx)):
        weather[t] = 0.995 * weather[t - 1] + rng.normal(0, 180)

    conso = 52000 + annual + daily + weekly + holiday + weather + rng.normal(0, 600, len(idx))
    df = pd.DataFrame({"consommation": conso}, index=idx)

    if anomalies:
        for pos in rng.choice(np.arange(24 * 200, len(idx) - 48), size=8, replace=False):
            df.iloc[pos : pos + 3, 0] += rng.choice([-1, 1]) * 9000

    # Prévision « RTE » simulée : bonne, car elle « connaît » la composante météo.
    df["prevision_j1"] = df["consommation"] - rng.normal(0, 900, len(idx))
    nuc = 42000 + 4000 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    df["nucleaire"] = nuc + rng.normal(0, 800, len(idx))
    df["eolien"] = np.clip(5000 + 3000 * rng.standard_normal(len(idx)).cumsum() / 200, 500, 18000)
    df["solaire"] = np.clip(9000 * np.sin(np.pi * (hour - 6) / 14), 0, None) * (1 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365.25))
    df["hydraulique"] = 7000 + 2000 * np.sin(2 * np.pi * (doy - 120) / 365.25)
    df["gaz"] = np.clip(df["consommation"] - df[["nucleaire", "eolien", "solaire", "hydraulique"]].sum(axis=1), 1000, None)
    df["taux_co2"] = 15 + 0.0045 * df["gaz"]
    return df

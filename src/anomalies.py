"""
Détection d'anomalies de consommation à partir des résidus du backtest.

Une observation hors de [q10, q90] n'est pas une anomalie : cela arrive 20 % du temps
par construction. On marque plutôt les résidus extrêmes avec un z-score robuste
(médiane et MAD), peu sensible aux anomalies qu'il cherche justement à repérer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_STD = 1.4826  # rend la MAD comparable à un écart-type sous hypothèse gaussienne


def robust_zscore(residuals: pd.Series) -> pd.Series:
    med = residuals.median()
    mad = (residuals - med).abs().median()
    if mad == 0 or np.isnan(mad):
        return pd.Series(0.0, index=residuals.index)
    return (residuals - med) / (MAD_TO_STD * mad)


def detect_anomalies(bt: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    """Ajoute résidu, z-score robuste et indicateur d'anomalie (|z| > seuil)."""
    out = bt.copy()
    out["residu"] = out["reel"] - out["q50"]
    out["z_robuste"] = robust_zscore(out["residu"])
    out["anomalie"] = out["z_robuste"].abs() > threshold
    out["sens"] = np.where(out["residu"] > 0, "sur-consommation", "sous-consommation")
    return out

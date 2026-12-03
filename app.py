"""
Dashboard énergétique RTE France : analyse, prévision J+1 et détection d'anomalies.

Source principale : API éCO2mix de RTE (plateforme ODRÉ), sans clé.
Secours : import d'un CSV éCO2mix si l'API est indisponible.
Lancement : streamlit run app.py
"""
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anomalies import detect_anomalies
from src.backtest import forecast_next_day, interval_scores, rolling_backtest, score_table
from src.data import TZ, load_from_api, load_from_csv, to_hourly
from src.model import feature_importance

st.set_page_config(page_title="Dashboard énergétique RTE France", layout="wide")

LABELS = {
    "consommation": "Consommation", "prevision_j1": "Prévision J-1 RTE",
    "nucleaire": "Nucléaire", "gaz": "Gaz", "charbon": "Charbon", "fioul": "Fioul",
    "eolien": "Éolien", "solaire": "Solaire", "hydraulique": "Hydraulique",
    "bioenergies": "Bioénergies",
}


# ---------------------------------------------------------------------------
# Chargement (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Téléchargement des données éCO2mix…")
def get_api_data(start: date, end: date) -> pd.DataFrame:
    return to_hourly(load_from_api(start, end))


@st.cache_data(show_spinner="Lecture du fichier…")
def get_csv_data(file) -> pd.DataFrame:
    return to_hourly(load_from_csv(file))


@st.cache_data(show_spinner="Backtest en cours (réentraînements successifs)…")
def get_backtest(df: pd.DataFrame, n_days: int, retrain_every: int, calibrate: bool):
    return rolling_backtest(df, n_days=n_days, retrain_every=retrain_every, calibrate=calibrate)


@st.cache_data(show_spinner="Entraînement et prévision J+1…")
def get_forecast(df: pd.DataFrame, calibrate: bool):
    day, pred, models = forecast_next_day(df, calibrate=calibrate)
    return day, pred, feature_importance(models), models.get("correction", 0.0)


def local_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = out.index.tz_convert(TZ)
    return out


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
st.sidebar.header("Source des données")
source = st.sidebar.radio("Source", ["API éCO2mix RTE", "CSV éCO2mix (secours)"])

df = None
if source == "API éCO2mix RTE":
    months = st.sidebar.slider("Historique chargé (mois)", 6, 36, 18)
    end = date.today() + timedelta(days=1)
    try:
        df = get_api_data(end - timedelta(days=30 * months), end)
    except Exception as exc:  # message lisible plutôt qu'une trace complète
        st.title("Dashboard énergétique RTE France")
        st.error(f"API éCO2mix injoignable : {exc}")
        st.info("Réessayez plus tard, ou passez en mode « CSV éCO2mix (secours) » dans la barre latérale.")
        st.stop()
else:
    up = st.sidebar.file_uploader("CSV éCO2mix national", type=["csv"])
    if up is not None:
        df = get_csv_data(up)

if df is None or df.empty:
    st.title("Dashboard énergétique RTE France")
    st.info("Importez un CSV éCO2mix dans la barre latérale.")
    st.stop()

st.sidebar.header("Modèle")
calibrate = st.sidebar.checkbox("Calibration conforme de l'intervalle (CQR)", value=True)
n_days = st.sidebar.slider("Jours de backtest", 7, 60, 28)
retrain_every = st.sidebar.select_slider("Réentraînement tous les … jours", [1, 3, 7, 14], value=7)
threshold = st.sidebar.slider("Seuil d'anomalie (|z| robuste)", 2.5, 6.0, 3.5, 0.5)

# ---------------------------------------------------------------------------
# En-tête
# ---------------------------------------------------------------------------
dfl = local_index(df)
st.title("Dashboard énergétique RTE France")
st.caption(
    f"{dfl.index.min():%d/%m/%Y} → {dfl.index.max():%d/%m/%Y %H:%M} (heure de Paris) · "
    f"{len(df):,} heures · source : {source}".replace(",", " ")
)

last7 = dfl[dfl.index >= dfl.index.max() - pd.Timedelta(days=7)]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Consommation moyenne (7 j)", f"{last7['consommation'].mean():,.0f} MW".replace(",", " "))
k2.metric("Pointe (7 j)", f"{last7['consommation'].max():,.0f} MW".replace(",", " "))
if "nucleaire" in dfl:
    k3.metric("Part nucléaire (7 j)", f"{100 * last7['nucleaire'].sum() / last7['consommation'].sum():.0f} %")
if "taux_co2" in dfl:
    k4.metric("CO₂ moyen (7 j)", f"{last7['taux_co2'].mean():.0f} g/kWh")

tab_expl, tab_prev, tab_bt, tab_ano = st.tabs(
    ["Analyse", "Prévision J+1", "Backtest", "Anomalies"]
)

# ---------------------------------------------------------------------------
# Onglet 1 : analyse descriptive
# ---------------------------------------------------------------------------
with tab_expl:
    window = st.select_slider("Fenêtre affichée", ["7 jours", "30 jours", "90 jours", "Tout"], "30 jours")
    days = {"7 jours": 7, "30 jours": 30, "90 jours": 90}.get(window)
    view = dfl if days is None else dfl[dfl.index >= dfl.index.max() - pd.Timedelta(days=days)]

    fig = go.Figure()
    fig.add_scatter(x=view.index, y=view["consommation"], name="Consommation réalisée")
    if "prevision_j1" in view:
        fig.add_scatter(x=view.index, y=view["prevision_j1"], name="Prévision J-1 RTE",
                        line=dict(dash="dot"))
    fig.update_layout(height=380, yaxis_title="MW", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    sources = [c for c in ["nucleaire", "hydraulique", "eolien", "solaire", "bioenergies",
                           "gaz", "charbon", "fioul"] if c in view]
    if sources:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Mix de production")
            daily = view[sources].resample("D").mean()
            fig = px.area(daily.rename(columns=LABELS), labels={"value": "MW moyen", "variable": ""})
            fig.update_layout(height=340)
            st.plotly_chart(fig, width="stretch")
        with c2:
            st.subheader("Profil horaire moyen")
            prof = view.groupby([view.index.dayofweek >= 5, view.index.hour])["consommation"].mean()
            prof = prof.rename_axis(["week_end", "heure"]).reset_index()
            prof["jour"] = prof["week_end"].map({False: "Semaine", True: "Week-end"})
            fig = px.line(prof, x="heure", y="consommation", color="jour",
                          labels={"consommation": "MW", "jour": ""})
            fig.update_layout(height=340)
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Onglet 2 : prévision J+1
# ---------------------------------------------------------------------------
with tab_prev:
    day, pred, importance, correction = get_forecast(df, calibrate)
    predl = local_index(pred)
    hist = dfl[dfl.index >= predl.index.min() - pd.Timedelta(days=3)]

    jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    d = pd.Timestamp(day)
    st.subheader(f"Prévision de la consommation du {jours[d.dayofweek]} {d:%d/%m/%Y}")
    st.caption(
        "Prévision émise à 00:00 avec les seules données disponibles à cet instant. "
        "Bande : intervalle de prédiction à 80 % [q10, q90]"
        + (f", élargi de {correction:,.0f} MW par calibration conforme." if calibrate else ".")
    )
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist["consommation"], name="Observé", line=dict(color="#1f77b4"))
    fig.add_scatter(x=predl.index, y=predl["q90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=predl.index, y=predl["q10"], fill="tonexty", line=dict(width=0),
                    fillcolor="rgba(255,127,14,0.2)", name="Intervalle 80 %")
    fig.add_scatter(x=predl.index, y=predl["q50"], name="Prévision médiane", line=dict(color="#ff7f0e"))
    if "rte_j1" in predl and predl["rte_j1"].notna().any():
        fig.add_scatter(x=predl.index, y=predl["rte_j1"], name="Prévision J-1 RTE",
                        line=dict(dash="dot", color="gray"))
    fig.update_layout(height=420, yaxis_title="MW", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Prévision horaire**")
        table = predl[["q10", "q50", "q90"]].round(0).astype(int)
        table.index = table.index.strftime("%H:%M")
        st.dataframe(table, width="stretch", height=300)
    with c2:
        st.markdown("**Variables les plus utiles au modèle (gain, %)**")
        fig = px.bar(importance.head(10)[::-1], orientation="h", labels={"value": "%", "index": ""})
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Onglet 3 : backtest
# ---------------------------------------------------------------------------
with tab_bt:
    try:
        bt = get_backtest(df, n_days, retrain_every, calibrate)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    st.subheader(f"Backtest à origine glissante sur {n_days} jours")
    st.caption(
        "Chaque jour est prévu par un modèle entraîné uniquement sur le passé. "
        "La prévision J-1 de RTE intègre la météo : c'est une référence haute, pas un concurrent à armes égales."
    )
    st.dataframe(score_table(bt).style.format("{:,.1f}"), width="stretch")
    scores = interval_scores(bt)
    cols = st.columns(len(scores))
    for col, (name, value) in zip(cols, scores.items()):
        col.metric(name, f"{value:,.1f}".replace(",", " "))

    btl = local_index(bt)
    fig = go.Figure()
    fig.add_scatter(x=btl.index, y=btl["q90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=btl.index, y=btl["q10"], fill="tonexty", line=dict(width=0),
                    fillcolor="rgba(255,127,14,0.2)", name="Intervalle 80 %")
    fig.add_scatter(x=btl.index, y=btl["reel"], name="Observé", line=dict(color="#1f77b4"))
    fig.add_scatter(x=btl.index, y=btl["q50"], name="Prévision médiane", line=dict(color="#ff7f0e"))
    fig.update_layout(height=400, yaxis_title="MW", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    err = btl.assign(erreur_abs=(btl["reel"] - btl["q50"]).abs())
    by_hour = err.groupby(err.index.hour)["erreur_abs"].mean()
    fig = px.bar(by_hour, labels={"value": "MAE (MW)", "index": "Heure"}, title="Erreur absolue moyenne par heure")
    fig.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Onglet 4 : anomalies
# ---------------------------------------------------------------------------
with tab_ano:
    an = local_index(detect_anomalies(bt, threshold))
    flagged = an[an["anomalie"]]
    st.subheader(f"{len(flagged)} heure(s) anormale(s) sur la période de backtest")
    st.caption(
        "Anomalie : écart à la prévision médiane dont le z-score robuste (médiane, MAD) dépasse "
        f"{threshold}. Sortir de l'intervalle 80 % ne suffit pas : cela arrive 1 heure sur 5 par construction."
    )
    fig = go.Figure()
    fig.add_scatter(x=an.index, y=an["reel"], name="Observé", line=dict(color="#1f77b4"))
    fig.add_scatter(x=an.index, y=an["q50"], name="Prévision médiane", line=dict(color="#ff7f0e", dash="dot"))
    fig.add_scatter(x=flagged.index, y=flagged["reel"], mode="markers", name="Anomalie",
                    marker=dict(color="red", size=10, symbol="x"))
    fig.update_layout(height=400, yaxis_title="MW", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    if not flagged.empty:
        show = flagged[["reel", "q50", "residu", "z_robuste", "sens"]].round(1)
        show.index = show.index.strftime("%d/%m/%Y %H:%M")
        st.dataframe(show, width="stretch")

st.sidebar.markdown("---")
st.sidebar.caption("Données : RTE, éCO2mix, via Open Data Réseaux Énergies (ODRÉ).")

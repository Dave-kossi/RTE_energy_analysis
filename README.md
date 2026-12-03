# Dashboard énergétique RTE France

Analyse de la production et de la consommation électrique française, **prévision J+1 de la
consommation avec intervalle de confiance**, backtest et détection d'anomalies.
Données : **API éCO2mix de RTE** (plateforme Open Data Réseaux Énergies, ODRÉ), sans clé.

## Ce que fait l'application

| Onglet | Contenu |
|---|---|
| Analyse | Consommation réalisée vs prévision J-1 de RTE, mix de production, profils horaires |
| Prévision J+1 | Prévision horaire du lendemain : médiane + intervalle à 80 % (quantiles 10 % et 90 %) |
| Backtest | Évaluation à origine glissante, comparaison à des références naïves et à la prévision RTE |
| Anomalies | Heures dont l'écart à la prévision est extrême (z-score robuste) |

## Données

- `eco2mix-national-cons-def` : historique consolidé et définitif (pas 30 min)
- `eco2mix-national-tr` : temps réel des derniers mois (pas 15 min)

Les deux jeux sont fusionnés (le consolidé est prioritaire sur la période commune), puis agrégés
au pas horaire **en UTC** : cela évite les heures doublées ou manquantes aux changements d'heure.
Les variables calendaires (heure, jour, jours fériés) sont calculées en heure de Paris.

## Méthode de prévision

**Cadre** : la prévision du jour J+1 est émise à 00:00, quand toute la journée J est connue.
Toutes les variables issues de la consommation sont donc décalées d'au moins 24 h, et une garde
supprime toute valeur postérieure à l'émission (cas de la journée de 25 h en octobre).

**Variables** : heure, jour de semaine, mois, week-end, jours fériés et veilles/lendemains,
saisonnalité annuelle (sin/cos), retards 24/48/72/168/336 h, moyennes et extrêmes glissants.

**Modèle** : trois LightGBM entraînés avec la perte quantile (pinball) pour q10, q50 et q90.
La médiane est la prévision ponctuelle ; les quantiles sont réordonnés pour ne jamais se croiser.

**Calibration conforme (CQR)** : un modèle quantile seul produit des intervalles trop étroits.
On met de côté les 28 derniers jours d'entraînement, on mesure de combien l'intervalle a raté
les valeurs réelles, et on l'élargit de cette marge.

**Backtest** : pour chaque jour testé, le modèle n'a vu que le passé (réentraînement périodique).
Références : persistance J-1, naïf saisonnier J-7 et prévision J-1 publiée par RTE.
Métriques : MAE, RMSE, MAPE, pertes pinball, couverture et largeur de l'intervalle.

**Anomalies** : z-score robuste (médiane, MAD) des résidus du backtest. Sortir de l'intervalle
à 80 % n'est pas une anomalie : cela arrive une heure sur cinq par construction.

## Limites connues

- **Pas de données météo** : la température explique l'essentiel des écarts en hiver
  (chauffage électrique). La prévision J-1 de RTE, qui l'utilise, reste donc meilleure.
  Ajouter une prévision de température (par exemple Météo-France ou Open-Meteo) est
  l'amélioration prioritaire.
- La garantie de couverture de la CQR suppose des données stables dans le temps ; sur une
  série qui change de régime (vague de froid), la couverture réelle peut rester sous 80 %.
- L'export ODRÉ est lent sur de longues périodes : les données sont mises en cache 1 h.

## Lancer le projet

```bash
pip install -r requirements.txt
python check_api.py          # vérifie l'accès à l'API et les colonnes reçues
streamlit run app.py
pytest -q                    # tests (données synthétiques, sans réseau)
```

## Structure

```text
app.py              interface Streamlit
check_api.py        test de connexion à l'API éCO2mix
src/data.py         API ODRÉ, CSV de secours, passage au pas horaire
src/features.py     variables, règle anti-fuite
src/model.py        LightGBM quantiles + calibration conforme
src/backtest.py     backtest à origine glissante, prévision J+1
src/metrics.py      MAE, RMSE, MAPE, pinball, couverture
src/anomalies.py    z-score robuste des résidus
src/synthetic.py    données synthétiques (tests uniquement)
tests/              tests du pipeline et du parsing API
```

Auteur : Kossi NOUMAGNO, Master 2 Ingénierie Mathématique & Data Science (UHA).

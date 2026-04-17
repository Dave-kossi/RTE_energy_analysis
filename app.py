"""
 Analyse Interactive du Réseau de Transport d'Électricité (RTE) France
 Données: Production, Consommation, Émissions CO2, Échanges transfrontaliers
"""

# =============================================================================
# 1. IMPORTS - Bibliothèques nécessaires
# =============================================================================
import streamlit as st       # Interface web interactive
import pandas as pd       # Manipulation de données
import plotly.express as px # Graphiques interactifs
import plotly.graph_objects as go # Graphiques personnalisés

# =============================================================================
# 2. CONFIGURATION DE LA PAGE
# =============================================================================
# Définition du titre, layout large et icône ⚡
st.set_page_config(
    page_title="EDA RTE France", 
    layout="wide"
)

# =============================================================================
# 3. CHARGEMENT DES DONNÉES
# =============================================================================
@st.cache_data  # Cache les données pour éviter rechargement à chaque interaction
def load_data():
    """
    Charge le fichier CSV et convertit la colonne Date en datetime
    """
    df = pd.read_csv('data.csv', sep=';')  # Séparateur = point-virgule
    df['Date - Heure'] = pd.to_datetime(df['Date - Heure'])  # Conversion date
    return df.sort_values('Date - Heure').reset_index(drop=True)  # Tri chronologique

df = load_data()  # Chargement des données

# =============================================================================
# 4. FILTRES LATÉRAUX - Sélection de la période
# =============================================================================
st.sidebar.header("Filtres")

# Liste des périodes prédéfinies
preset = st.sidebar.selectbox(
    "Periode", 
    ["Tout", "Aujourd'hui", "Hier", "7 derniers jours", "30 derniers jours", "Personnalisé"], 
    index=3
)

# Dates min et max du dataset
min_date = df['Date - Heure'].min().date()
max_date = df['Date - Heure'].max().date()

# =============================================================================
# 5. APPLICATION DES FILTRES
# =============================================================================
import datetime as datetime  # Pour calculate les dates relatives

if preset == "Aujourd'hui":
    #=Aujourd'hui = dernière date
    date_range = [max_date, max_date]
elif preset == "Hier":
    #Hier =max_date - 1 jour
    date_range = [max_date - datetime.timedelta(days=1), max_date - datetime.timedelta(days=1)]
elif preset == "7 derniers jours":
    #max - 6 jours
    date_range = [max_date - datetime.timedelta(days=6), max_date]
elif preset == "30 derniers jours":
    #max - 29 jours
    date_range = [max_date - datetime.timedelta(days=29), max_date]
elif preset == "Tout":
    #Toutes les dates dispo
    date_range = [min_date, max_date]
else:
    #Mode personnalisé - выбор manuel
    date_range = st.sidebar.date_input("Dates", [min_date, max_date])

# Application du filtre
if len(date_range) == 2:
    mask = (df['Date - Heure'].dt.date >= date_range[0]) & (df['Date - Heure'].dt.date <= date_range[1])
    df_filtered = df.loc[mask].copy()
else:
    #Pas de filtre
    df_filtered = df

# =============================================================================
# 6. EN-TÊTE ET KPI - Indicateurs clés
# =============================================================================
st.title("Analyse Interactive - RTE France")
st.caption(f"Données: {df_filtered['Date - Heure'].min().strftime('%Y-%m-%d')} → {df_filtered['Date - Heure'].max().strftime('%Y-%m-%d')} | {len(df_filtered)} enregistrements")

# Calcul de la volatilité (Coefficient de Variation)
# Formule: (Écart-type / Moyenne) × 100
vol_cons = df_filtered['Consommation (MW)'].std() / df_filtered['Consommation (MW)'].mean() * 100
vol_nucleaire = df_filtered['Nucléaire (MW)'].std() / df_filtered['Nucléaire (MW)'].mean() * 100
vol_co2 = df_filtered['Taux de CO2 (g/kWh)'].std() / df_filtered['Taux de CO2 (g/kWh)'].mean() * 100

# =============================================================================
# AFFICHAGE DES KPI - Métriques principales
# =============================================================================
col_main1, col_main2, col_main3, col_main4 = st.columns(4)

# Consommation totale (MW) - Moyenne sur la période
col_main1.metric(
    "Consommation", 
    f"{df_filtered['Consommation (MW)'].mean():,.0f} MW"
)

# Production nucleaire (base du mix francais)
col_main2.metric(
    "Nucleaire", 
    f"{df_filtered['Nucléaire (MW)'].mean():,.0f} MW"
)

# Énergies renouvelables (Eolien + Solaire + Hydraulique)
col_main3.metric(
    "ENR", 
    f"{df_filtered[['Eolien (MW)', 'Solaire (MW)', 'Hydraulique (MW)']].sum(axis=1).mean():,.0f} MW"
)

# Émissions CO2 (grammes par kWh)
col_main4.metric(
    "CO2", 
    f"{df_filtered['Taux de CO2 (g/kWh)'].mean():.0f} g/kWh"
)

# =============================================================================
# AFFICHAGE DE LA VOLATILITÉ - Mesure de variabilité
# =============================================================================
col_v1, col_v2, col_v3 = st.columns(3)

# Volatilité de la consommation
col_v1.metric(
    "Vol. Consommation", 
    f"{vol_cons:.1f}%"
)

# Volatilité nucleaire
col_v2.metric(
    "Vol. Nucleaire", 
    f"{vol_nucleaire:.1f}%"
)

# Volatilité des émissions CO2
col_v3.metric(
    "Vol. CO2", 
    f"{vol_co2:.1f}%"
)

# =============================================================================
# EXPLICATION DE LA VOLATILITÉ
# =============================================================================
st.caption("""
**Formule Volatilité (%):** Vol = (Écart-type / Moyenne) × 100

Interprétation:
- < 10% : Stable (faible variabilité)
- 10-20% : Modérée 
- > 20% : Volatile (forte variabilité)
""")

# =============================================================================
# 7. ONGLETS - Différentes vues d'analyse
# =============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Consommation", 
    "Mix Energetique", 
    "CO2", 
    "Echanges", 
    "Donnees"
])

# =============================================================================
# ONGLET 1: CONSOMMATION VS PRÉVISION
# =============================================================================
with tab1:
    st.subheader("Consommation vs Prévision")
    
    # Création du graphique vide
    fig = go.Figure()
    
    # Courbe 1: Consommation réelle
    fig.add_trace(go.Scatter(
        x=df_filtered['Date - Heure'], 
        y=df_filtered['Consommation (MW)'], 
        name='Consommation réelles', 
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Courbe 2: Prévision J (faite la veille)
    fig.add_trace(go.Scatter(
        x=df_filtered['Date - Heure'], 
        y=df_filtered['Prévision J (MW)'], 
        name='Prévision J', 
        line=dict(color='#ff7f0e', width=2, dash='dot')
    ))
    
    # Configuration du graphique
    fig.update_layout(
        xaxis_title="Date", 
        yaxis_title="MW (Mégawatts)", 
        hovermode="x unified",  # Afficher les deux valeurs au survol
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # -------------------------------------------------------------------------
    # Sous-graphiques: Distribution et Erreur
    # -------------------------------------------------------------------------
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution Consommation")
        # Histogramme de la consommation
        fig_hist = px.histogram(
            df_filtered, 
            x="Consommation (MW)", 
            nbins=30, 
            color_discrete_sequence=['#1f77b4']
        )
        fig_hist.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with col2:
        st.subheader("Erreur de Prévision")
        # Calcul: Réelle - Prévision
        df_filtered['Erreur'] = df_filtered['Consommation (MW)'] - df_filtered['Prévision J (MW)']
        
        # Histogramme des erreurs
        fig_err = px.histogram(
            df_filtered, 
            x="Erreur", 
            nbins=30, 
            color_discrete_sequence=['#9467bd']
        )
        fig_err.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_err, use_container_width=True)
        
        # Métriques d'erreur
        # MAE = Mean Absolute Error (erreur absolue moyenne)
        mae = df_filtered['Erreur'].abs().mean()
        # RMSE = Root Mean Square Error
        rmse = (df_filtered['Erreur']**2).mean()**0.5
        st.caption(f"MAE: {mae:,.0f} MW | RMSE: {rmse:,.0f} MW")

# =============================================================================
# ONGLET 2: MIX ÉNERGÉTIQUE
# =============================================================================
with tab2:
    st.subheader("Mix Énergétique")
    
    # Liste des sources d'énergie
    energy_sources = [
        'Nucléaire (MW)', 
        'Gaz (MW)', 
        'Eolien (MW)', 
        'Solaire (MW)', 
        'Hydraulique (MW)'
    ]
    
    # Graphique empilé (stack) - chaque source s'ajoute à la précédente
    fig = go.Figure()
    for source in energy_sources:
        fig.add_trace(go.Scatter(
            x=df_filtered['Date - Heure'], 
            y=df_filtered[source], 
            stackgroup='one',  # Empilage des courbes
            name=source.replace(' (MW)', ''),  # Nom sans (MW)
            line=dict(width=0.5), 
            fill='tonexty'  # Remplir jusqu'à la courbe précédente
        ))
    fig.update_layout(
        yaxis_title="MW", 
        hovermode="x unified", 
        height=400, 
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # -------------------------------------------------------------------------
    # Répartition et Comparaison
    # -------------------------------------------------------------------------
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Répartition Moyenne")
        # Calcul des moyennes
        avg_values = {s.replace(' (MW)', ''): df_filtered[s].mean() for s in energy_sources}
        
        # Diagramme circulaire
        fig_pie = px.pie(
            names=list(avg_values.keys()), 
            values=list(avg_values.values()), 
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_pie.update_layout(height=300)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col2:
        st.subheader("Part Renewables vs Nucléaire vs Fossile")
        # Calcul des totaux
        df_filtered['Renouvelables'] = df_filtered[['Eolien (MW)', 'Solaire (MW)', 'Hydraulique (MW)']].sum(axis=1)
        df_filtered['Fossile'] = df_filtered[['Fioul (MW)', 'Charbon (MW)', 'Gaz (MW)']].sum(axis=1)
        
        # Graphique en barres empilées
        fig_bar = go.Figure(data=[
            go.Bar(
                name='Nucléaire', 
                x=df_filtered['Date - Heure'].dt.date, 
                y=df_filtered['Nucléaire (MW)'], 
                marker_color='#d62728'
            ),
            go.Bar(
                name='Renouvelables', 
                x=df_filtered['Date - Heure'].dt.date, 
                y=df_filtered['Renouvelables'], 
                marker_color='#2ca02c'
            ),
            go.Bar(
                name='Fossile', 
                x=df_filtered['Date - Heure'].dt.date, 
                y=df_filtered['Fossile'], 
                marker_color='#ff7f0e'
            )
        ])
        fig_bar.update_layout(barmode='stack', height=300, xaxis_title="Date", yaxis_title="MW")
        st.plotly_chart(fig_bar, use_container_width=True)

# =============================================================================
# ONGLET 3: ÉMISSIONS CO2
# =============================================================================
with tab3:
    st.subheader("Émissions CO2 (g/kWh)")
    
    # Graphique aire
    fig = px.area(
        df_filtered, 
        x='Date - Heure', 
        y='Taux de CO2 (g/kWh)', 
        color_discrete_sequence=['#9467bd']
    )
    fig.update_layout(height=400, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Corrélation entre les variables")
    # Matrice de corrélation
    df_corr = df_filtered[
        ['Consommation (MW)', 'Nucléaire (MW)', 'Gaz (MW)', 
         'Eolien (MW)', 'Solaire (MW)', 'Taux de CO2 (g/kWh)']
    ].corr()
    
    # Heatmap
    fig_heat = px.imshow(
        df_corr, 
        text_auto=True, 
        color_continuous_scale='RdBu_r',  # Rouge=negatif, Bleu=positif
        zmin=-1, zmax=1
    )
    fig_heat.update_layout(height=350)
    st.plotly_chart(fig_heat, use_container_width=True)
    
    st.caption("""
    Interprétation heatmap:
    - +1 : Corrélation positive forte (variables évoluent ensemble)
    - -1 : Corrélation négative (variables évoluent en sens inverse)
    - 0 : Aucune corrélation
    """)

# =============================================================================
# ONGLET 4: ÉCHANGES TRANSFRONTALIERS
# =============================================================================
with tab4:
    st.subheader("Échanges Transfrontaliers")
    
    # Liste des pays voisins
    import_cols = [
        'Ech. comm. Italie (MW)', 
        'Ech. comm. Angleterre (MW)', 
        'Ech. comm. Espagne (MW)', 
        'Ech. comm. Suisse (MW)', 
        'Ech. comm. Allemagne-Belgique (MW)'
    ]
    
    # Sélection multiple des pays à afficher
    selected_countries = st.multiselect(
        "Pays", 
        [c.replace('Ech. comm. ', '').replace(' (MW)', '') for c in import_cols], 
        default=["Angleterre", "Suisse"]
    )
    
    # Graphique temporel
    fig = go.Figure()
    for col in import_cols:
        country = col.replace('Ech. comm. ', '').replace(' (MW)', '')
        if country in selected_countries:
            fig.add_trace(go.Scatter(
                x=df_filtered['Date - Heure'], 
                y=df_filtered[col], 
                name=country, 
                line=dict(width=2)
            ))
    
    # Ligne horizontale à 0
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(height=350, hovermode="x unified", yaxis_title="MW")
    st.plotly_chart(fig, use_container_width=True)
    
    st.caption("""
    Signification:
    - Valeur positive (+) = Export: la France vend de l'électricité au pays
    - Valeur négative (-) = Import: la France achète de l'électricité du pays
    """)
    
    # -------------------------------------------------------------------------
    # Statistiques par pays
    # -------------------------------------------------------------------------
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Moyenne par Pays")
        mean_ex = {c.replace('Ech. comm. ', '').replace(' (MW)', ''): df_filtered[c].mean() for c in import_cols}
        fig_box = px.bar(
            x=list(mean_ex.keys()), 
            y=list(mean_ex.values()), 
            color=list(mean_ex.keys()), 
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        fig_box.update_layout(height=300, showlegend=False, yaxis_title="MW")
        st.plotly_chart(fig_box, use_container_width=True)
        
    with col2:
        st.subheader("Volatilité (Écart-type)")
        std_ex = {c.replace('Ech. comm. ', '').replace(' (MW)', ''): df_filtered[c].std() for c in import_cols}
        fig_std = px.bar(
            x=list(std_ex.keys()), 
            y=list(std_ex.values()), 
            color=list(std_ex.keys()), 
            color_discrete_sequence=px.colors.qualitative.Pastel1
        )
        fig_std.update_layout(height=300, showlegend=False, yaxis_title="MW")
        st.plotly_chart(fig_std, use_container_width=True)

# =============================================================================
# ONGLET 5: DONNÉES BRUTES
# =============================================================================
with tab5:
    st.subheader("Données Brutes")
    
    # Sélection des colonnes à afficher
    cols_select = st.multiselect(
        "Colonnes à afficher", 
        df.columns.tolist(), 
        default=['Date - Heure', 'Consommation (MW)', 'Prévision J (MW)', 'Nucléaire (MW)', 'Taux de CO2 (g/kWh)']
    )
    
    # Affichage du dataframe
    st.dataframe(df_filtered[cols_select], use_container_width=True)
    
    # Bouton de téléchargement CSV
    st.download_button(
        "Telecharger CSV", 
        df_filtered[cols_select].to_csv(index=False), 
        "rte_data.csv", 
        "text/csv"
    )

# =============================================================================
# 8. PIED DE PAGE - Informations
# =============================================================================
st.sidebar.markdown("---")
st.sidebar.markdown("**À propos**")
st.sidebar.info("""
Données RTE France
Réseau de Transport d'Électricité

Source: Open Data Réseaux Énergies
https://odre.opendatasoft.com
""")
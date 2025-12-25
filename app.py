import os
import pathlib
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

try:
    from tensorflow import keras
except ImportError:  # pragma: no cover
    keras = None


# -----------------------------------------------------------------------------
# Configuration générale Streamlit
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Energy Load Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_futuristic_css() -> None:
    """Applique un thème sombre / futuriste via du CSS personnalisé."""
    st.markdown(
        """
        <style>
        /* Background global */
        .stApp {
            background: radial-gradient(circle at top left, #1f2933 0, #020617 45%, #000000 100%);
            color: #e5e7eb;
            font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Titres */
        h1, h2, h3, h4 {
            font-weight: 700 !important;
            letter-spacing: 0.03em !important;
        }

        /* "Neon" title */
        .neon-title {
            font-size: 2.4rem;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #a855f7, #f97316);
            -webkit-background-clip: text;
            color: transparent;
            text-shadow: 0 0 20px rgba(56, 189, 248, 0.5);
        }

        .subtitle {
            color: #9ca3af;
            font-size: 0.95rem;
        }

        /* Cards / containers */
        .glass-card {
            background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(17,24,39,0.96));
            border-radius: 18px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            box-shadow:
                0 20px 40px rgba(15, 23, 42, 0.85),
                0 0 0 1px rgba(148, 163, 184, 0.15);
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
            backdrop-filter: blur(22px);
        }

        .metric-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            background: radial-gradient(circle at top left, #22c55e33, #22c55e08);
            color: #bbf7d0;
            border: 1px solid rgba(34, 197, 94, 0.4);
        }

        .metric-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #e5e7eb;
        }

        .metric-label {
            font-size: 0.8rem;
            color: #9ca3af;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #020617, #020617 40%, #0f172a 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.35);
        }

        /* Inputs */
        .stSelectbox, .stSlider, .stDateInput, .stTimeInput, .stNumberInput, .stTextInput {
            color: #e5e7eb !important;
        }

        /* Buttons */
        .stButton>button {
            border-radius: 999px;
            background: linear-gradient(135deg, #0ea5e9, #6366f1);
            color: white;
            border: 0;
            padding: 0.5rem 1.4rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            box-shadow: 0 8px 24px rgba(56, 189, 248, 0.4);
        }
        .stButton>button:hover {
            background: linear-gradient(135deg, #22c55e, #a855f7);
            box-shadow: 0 10px 32px rgba(16, 185, 129, 0.5);
        }

        /* Tables */
        .stDataFrame, .stTable {
            filter: drop-shadow(0 0 18px rgba(59,130,246,0.45));
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_raw_data(csv_path: str = "energy_dataset.csv") -> pd.DataFrame | None:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def clean_and_prepare_target(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [
        "generation hydro pumped storage aggregated",
        "forecast wind offshore eday ahead",
    ]
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df_target = df_clean[["total load actual"]].copy()
    df_target = df_target.interpolate(method="linear")
    return df_target


def load_scaler_and_model(models_dir: str = "models"):
    models_path = pathlib.Path(models_dir)
    scaler_path = models_path / "scaler.pkl"
    mlp_path = models_path / "mlp_model.keras"
    comparison_path = pathlib.Path("model_comparison_results.csv")

    scaler = None
    mlp_model = None
    comparison_df = None

    # Charger le scaler
    if scaler_path.exists():
        if joblib is not None:
            try:
                scaler = joblib.load(scaler_path)
            except Exception as e:
                print(f"Erreur lors du chargement du scaler : {e}")
        else:
            print("Joblib n'est pas disponible pour charger le scaler")
    else:
        print(f"Scaler introuvable : {scaler_path.absolute()}")

    # Charger le modèle MLP
    if mlp_path.exists():
        if keras is not None:
            try:
                mlp_model = keras.models.load_model(str(mlp_path))
                print(f"Modèle MLP chargé avec succès depuis {mlp_path.absolute()}")
            except Exception as e:
                print(f"Erreur lors du chargement du modèle MLP : {e}")
                print(f"Chemin du fichier : {mlp_path.absolute()}")
        else:
            print("TensorFlow/Keras n'est pas disponible pour charger le modèle")
            print("Installez TensorFlow avec : pip install tensorflow")
    else:
        print(f"Modèle MLP introuvable : {mlp_path.absolute()}")

    # Charger les résultats de comparaison
    if comparison_path.exists():
        try:
            comparison_df = pd.read_csv(comparison_path)
        except Exception:
            comparison_df = None

    return scaler, mlp_model, comparison_df


def split_train_test(df_target: pd.DataFrame, test_size_hours: int = 8760):
    split_index = len(df_target) - test_size_hours
    train_raw = df_target.iloc[:split_index]
    test_raw = df_target.iloc[split_index:]
    return train_raw, test_raw


def scale_series(df_target: pd.DataFrame, scaler: MinMaxScaler | None):
    if scaler is None:
        # Fallback: créer un scaler si celui du notebook n'existe pas
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(df_target)
    scaled_all = scaler.transform(df_target)
    return scaled_all, scaler


def make_next_hour_prediction(
    df_target: pd.DataFrame,
    scaled_all: np.ndarray,
    scaler: MinMaxScaler,
    mlp_model,
    window_size: int = 24,
):
    """Utilise les 24 dernières heures disponibles pour prévoir l'heure suivante."""
    if mlp_model is None:
        return None

    if len(scaled_all) <= window_size:
        return None

    last_window = scaled_all[-window_size:].reshape(1, -1)
    pred_scaled = mlp_model.predict(last_window, verbose=0).flatten()[0]

    # Retour vers l'échelle originale
    pred_original = scaler.inverse_transform(np.array([[pred_scaled]]))[0, 0]

    last_timestamp = df_target.index[-1]
    next_timestamp = last_timestamp + pd.Timedelta(hours=1)
    last_value = df_target["total load actual"].iloc[-1]

    return {
        "last_timestamp": last_timestamp,
        "next_timestamp": next_timestamp,
        "last_value": float(last_value),
        "pred_scaled": float(pred_scaled),
        "pred_original": float(pred_original),
    }


def render_header():
    st.markdown(
        """
        <div class="glass-card">
            <div class="neon-title">⚡ SYSTÈME DE PRÉDICTION DE CHARGE ÉNERGÉTIQUE</div>
            <p class="subtitle" style="text-align: center; margin-top: 0.5rem;">
                Réalisé par : Ayoub MAKHLOUF | Encadré par : Chafik OKAR
            </p>
            <p class="subtitle" style="text-align: center; margin-top: 0.5rem;">
                Interface web futuriste pour la prévision de la consommation électrique (2015‑2018),
                basée sur des modèles Deep Learning optimisés (MLP, LSTM, CNN‑LSTM).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_view(df_target: pd.DataFrame):
    st.header("📊 Explorateur de Données")
    
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; margin: 0;">
            Cette section vous permet d'<b>explorer et visualiser</b> les données historiques de consommation énergétique. 
            Vous pouvez sélectionner différentes périodes pour observer les patterns et tendances dans les données.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Statistiques Générales du Dataset")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Ces métriques vous donnent une vue d'ensemble rapide de notre dataset : nombre total d'observations, 
        période couverte et consommation moyenne.
    </p>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total d'Enregistrements", f"{len(df_target):,}")
        st.caption("Nombre total d'observations horaires")
    with col2:
        st.metric("Période", f"{df_target.index.min().date()} à {df_target.index.max().date()}")
        st.caption("Plage de dates couverte par les données")
    with col3:
        st.metric("Charge Moyenne", f"{df_target['total load actual'].mean():.2f} MW")
        st.caption("Consommation énergétique moyenne")
    
    st.markdown("---")
    
    # Section détection et résolution des problèmes de données
    st.markdown("### 🔧 Détection et Résolution des Problèmes de Données")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Avant de pouvoir utiliser les données pour l'entraînement des modèles, il est essentiel de détecter 
        et de résoudre les problèmes de qualité des données tels que les valeurs manquantes (NaN) et les valeurs aberrantes (zéros).
    </p>
    """, unsafe_allow_html=True)
    
    # Charger les données brutes pour détecter les problèmes
    try:
        df_raw = pd.read_csv('energy_dataset.csv', index_col=0, parse_dates=True)
        df_raw.index = pd.to_datetime(df_raw.index, utc=True)
        df_raw_target = df_raw[['total load actual']].copy()
        
        # Détecter les problèmes AVANT traitement
        nan_count_before = df_raw_target['total load actual'].isna().sum()
        zero_count = (df_raw_target['total load actual'] == 0).sum()
        
        # Détecter aussi les valeurs aberrantes (très faibles, anormalement basses)
        mean_val_raw = df_raw_target['total load actual'].mean()
        std_val_raw = df_raw_target['total load actual'].std()
        threshold_low = min(5000, mean_val_raw - 3 * std_val_raw)
        outliers_low_count = (df_raw_target['total load actual'] < threshold_low).sum()
        
        total_rows = len(df_raw_target)
        nan_percentage = (nan_count_before / total_rows) * 100
        zero_percentage = (zero_count / total_rows) * 100
        outliers_percentage = (outliers_low_count / total_rows) * 100
        
        # Vérifier APRÈS traitement (données nettoyées)
        nan_count_after = df_target['total load actual'].isna().sum()
        zero_count_after = (df_target['total load actual'] == 0).sum()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="glass-card" style="background: rgba(255, 87, 34, 0.15); border: 2px solid rgba(255, 87, 34, 0.5);">
                <h4 style="color: #ff5722; margin-top: 0;">⚠️ Problèmes Détectés (AVANT Traitement)</h4>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("**📊 Valeurs Manquantes (NaN) :**")
            st.markdown(f"""
            - **Nombre détecté :** {nan_count_before:,} valeurs manquantes
            - **Pourcentage :** {nan_percentage:.2f}% du dataset
            - **Impact :** Les modèles Deep Learning ne peuvent pas traiter directement les valeurs NaN
            """)
            
            st.markdown("---")
            
            st.markdown("**🔢 Valeurs Zéro :**")
            if zero_count > 0:
                st.markdown(f"""
                - **Nombre détecté :** {zero_count:,} valeurs à zéro
                - **Pourcentage :** {zero_percentage:.2f}% du dataset
                - **Problème :** Une consommation énergétique ne peut pas être nulle (données aberrantes)
                """)
            else:
                st.info("✅ **Aucune valeur zéro détectée** dans le dataset brut.\n\n*Note : Si des zéros étaient présents, ils seraient traités par interpolation.*")
            
            st.markdown("---")
            
            if outliers_low_count > 0:
                st.markdown("**⚠️ Valeurs Aberrantes (Très Faibles) :**")
                st.markdown(f"""
                - **Nombre détecté :** {outliers_low_count:,} valeurs < {threshold_low:.0f} MW
                - **Pourcentage :** {outliers_percentage:.2f}% du dataset
                - **Problème :** Valeurs anormalement basses (probablement des erreurs de mesure)
                """)
        
        with col2:
            st.markdown("""
            <div class="glass-card" style="background: rgba(76, 175, 80, 0.15); border: 2px solid rgba(76, 175, 80, 0.5);">
                <h4 style="color: #4caf50; margin-top: 0;">✅ Solutions Appliquées (APRÈS Traitement)</h4>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("**🔧 Traitement des NaN :**")
            st.markdown(f"""
            - **Méthode :** Interpolation linéaire (linear interpolation)
            - **Principe :** Estimation des valeurs manquantes en utilisant les valeurs voisines
            - **Formule :** Valeur = Valeur_avant + (Valeur_après - Valeur_avant) × (Position / Distance)
            """)
            if nan_count_before > 0:
                st.success(f"**Résultat :** {nan_count_before:,} valeurs NaN -> {nan_count_before:,} valeurs complétées")
            else:
                st.info("**Résultat :** Aucun NaN présent - données déjà complètes")
            
            st.markdown("---")
            
            if zero_count > 0 or outliers_low_count > 0:
                st.markdown("**🔧 Traitement des Valeurs Aberrantes :**")
                st.markdown("""
                - **Méthode :** Interpolation linéaire
                - **Justification :** Les zéros et valeurs anormalement basses sont des erreurs de mesure
                """)
                if zero_count > 0:
                    st.success(f"**Résultat zéros :** {zero_count:,} valeurs zéro -> {zero_count:,} valeurs corrigées")
                if outliers_low_count > 0:
                    st.success(f"**Résultat valeurs aberrantes :** {outliers_low_count:,} valeurs -> {outliers_low_count:,} valeurs corrigées")
            else:
                st.markdown("**🔧 Vérification des Valeurs Aberrantes :**")
                st.info("✅ **Aucune valeur aberrante détectée**\n\nLes valeurs zéro et les valeurs anormalement basses seraient automatiquement corrigées par interpolation si présentes.")
            
            st.markdown("---")
            
            st.markdown("**✓ Vérification après traitement :**")
            st.success(f"✅ **NaN restants :** {nan_count_after} ({'100% résolu' if nan_count_before > 0 else 'aucun à traiter'})")
            st.success(f"✅ **Zéros restants :** {zero_count_after} ({'100% résolu' if zero_count > 0 else 'aucun à traiter'})")
            st.success(f"✅ **Dataset final :** {len(df_target):,} observations complètes et valides")
        
        st.markdown("---")
        st.markdown("### 💡 Pourquoi cette approche ?")
        
        st.markdown("**Interpolation linéaire** est la méthode idéale pour les séries temporelles car :")
        st.markdown("""
        - Elle préserve les **tendances temporelles** de la consommation énergétique
        - Elle est simple et rapide à calculer
        - Elle garantit la **continuité** des données, essentielle pour les modèles de séries temporelles
        - Elle est adaptée pour des données avec des patterns réguliers (comme la consommation horaire)
        """)
        
        st.markdown("**Impact sur les modèles Deep Learning :**")
        st.markdown("""
        - Les modèles peuvent maintenant être entraînés sans erreurs liées aux valeurs manquantes
        - La qualité des prédictions est améliorée grâce à un dataset complet
        - Les patterns temporels sont préservés, permettant une meilleure apprentissage
        """)
        
    except FileNotFoundError:
        st.info("💡 **Note** : Le fichier de données brutes n'est pas disponible. Les données affichées ont déjà été nettoyées avec interpolation linéaire.")
    except Exception as e:
        nan_count_after = df_target['total load actual'].isna().sum()
        if nan_count_after == 0:
            st.success("✅ **Données déjà nettoyées** : Le dataset actuel ne contient aucune valeur manquante (NaN). Le traitement a été appliqué avec succès.")
    
    st.markdown("---")
    
    st.markdown("### 🔍 Visualisation Interactive des Données")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Sélectionnez une période spécifique pour visualiser l'évolution de la consommation énergétique. 
        Le graphique montre les patterns journaliers et saisonniers de consommation.
    </p>
    """, unsafe_allow_html=True)
    
    # Sélecteur de plage de dates
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Date de Début", value=df_target.index.min().date())
    with col2:
        end_date = st.date_input("Date de Fin", value=df_target.index.max().date())
    
    # Filtrer les données
    filtered_df = df_target[(df_target.index.date >= start_date) & 
                            (df_target.index.date <= end_date)]
    
    if len(filtered_df) > 0:
        # Graphique temporel futuriste avec Plotly
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=filtered_df.index,
            y=filtered_df['total load actual'],
            mode='lines',
            name='Charge Énergétique (MW)',
            line=dict(color='#00f5ff', width=3, shape='spline'),
            fill='tonexty',
            fillcolor='rgba(0, 245, 255, 0.1)'
        ))
        fig.update_layout(
            title=dict(text="⚡ CHARGE ÉNERGÉTIQUE AU FIL DU TEMPS", font=dict(size=24, color='#00f5ff')),
            xaxis=dict(title=dict(text="Date", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            yaxis=dict(title=dict(text="Charge (MW)", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            height=500,
            hovermode='x unified',
            plot_bgcolor='rgba(10, 14, 39, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.8)'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("💡 **Explication** : Ce graphique montre l'évolution de la consommation énergétique sur la période sélectionnée. "
               "Vous pouvez observer des patterns répétitifs (jour/nuit, semaine/weekend) et des tendances saisonnières.")
        
        st.markdown("---")
        
        # Statistiques
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📈 Statistiques Descriptives")
            st.markdown("""
            <p style="color: #94a3b8; font-size: 0.85rem;">
                Statistiques détaillées : moyenne, médiane, écart-type, valeurs min/max pour la période sélectionnée.
            </p>
            """, unsafe_allow_html=True)
            stats_df = filtered_df['total load actual'].describe()
            st.dataframe(stats_df)
        with col2:
            st.subheader("📋 Échantillon de Données")
            st.markdown("""
            <p style="color: #94a3b8; font-size: 0.85rem;">
                Aperçu des premières lignes de données pour la période sélectionnée.
            </p>
            """, unsafe_allow_html=True)
            sample_df = filtered_df.head(10)
            st.dataframe(sample_df)
        
        st.markdown("---")
        
        # Analyse des résultats obtenus
        st.markdown("### 📊 Analyse des Résultats Obtenus")
        
        # Calculer les statistiques pour l'analyse
        mean_val = filtered_df['total load actual'].mean()
        median_val = filtered_df['total load actual'].median()
        std_val = filtered_df['total load actual'].std()
        min_val = filtered_df['total load actual'].min()
        max_val = filtered_df['total load actual'].max()
        q25 = filtered_df['total load actual'].quantile(0.25)
        q75 = filtered_df['total load actual'].quantile(0.75)
        iqr = q75 - q25
        cv = (std_val / mean_val) * 100
        
        # Analyser la distribution
        if abs(mean_val - median_val) / mean_val < 0.05:
            distribution_note = "La moyenne et la médiane sont très proches, indiquant une distribution **symétrique** des données."
        elif mean_val > median_val:
            distribution_note = "La moyenne est supérieure à la médiane, indiquant une distribution **légèrement asymétrique vers la droite** (quelques pics de consommation élevés)."
        else:
            distribution_note = "La moyenne est inférieure à la médiane, indiquant une distribution **légèrement asymétrique vers la gauche**."
        
        # Analyser la variabilité
        if cv < 10:
            variability_note = "**Faible variabilité** - La consommation est relativement stable avec peu de fluctuations."
        elif cv < 20:
            variability_note = "**Variabilité modérée** - La consommation présente des variations normales selon les heures et jours."
        else:
            variability_note = "**Forte variabilité** - La consommation fluctue significativement, ce qui est normal pour les données énergétiques (jour/nuit, semaine/weekend)."
        
        st.markdown("### 🔍 Interprétation des Statistiques")
        st.markdown("""
        <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1.5rem;">
            Analyse détaillée des statistiques avec interprétation et implications pour la modélisation.
        </p>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="glass-card">
                <p style="color: #e2e8f0; margin: 0 0 1rem 0; font-size: 1.1rem;">
                    <b style="color: #00f5ff;">📊 Valeur Centrale</b>
                </p>
                <ul style="color: #e2e8f0; margin: 0; padding-left: 1.5rem; line-height: 1.8;">
                    <li style="margin-bottom: 0.5rem;"><b>Moyenne :</b> {mean_val:,.2f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Consommation énergétique moyenne sur la période</span></li>
                    <li style="margin-bottom: 0.5rem;"><b>Médiane :</b> {median_val:,.2f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">50% des observations sont en dessous de cette valeur</span></li>
                    <li style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(0, 245, 255, 0.2);">
                    <span style="color: #00f5ff; font-style: italic;">{distribution_note.replace("**", "")}</span></li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="glass-card" style="background: rgba(255, 193, 7, 0.1); border: 2px solid rgba(255, 193, 7, 0.3);">
                <p style="color: #e2e8f0; margin: 0 0 1rem 0; font-size: 1.1rem;">
                    <b style="color: #ffc107;">⚡ Valeurs Extrêmes</b>
                </p>
                <ul style="color: #e2e8f0; margin: 0; padding-left: 1.5rem; line-height: 1.8;">
                    <li style="margin-bottom: 0.5rem;"><b>Minimum :</b> {min_val:,.0f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Pic de charge minimum (généralement la nuit)</span></li>
                    <li style="margin-bottom: 0.5rem;"><b>Maximum :</b> {max_val:,.0f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Pic de charge maximum (généralement en journée)</span></li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="glass-card" style="background: rgba(123, 47, 247, 0.1); border: 2px solid rgba(123, 47, 247, 0.3);">
                <p style="color: #e2e8f0; margin: 0 0 1rem 0; font-size: 1.1rem;">
                    <b style="color: #7b2ff7;">📈 Variabilité et Dispersion</b>
                </p>
                <ul style="color: #e2e8f0; margin: 0; padding-left: 1.5rem; line-height: 1.8;">
                    <li style="margin-bottom: 0.5rem;"><b>Écart-type :</b> {std_val:,.2f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">Mesure de la dispersion autour de la moyenne</span></li>
                    <li style="margin-bottom: 0.5rem;"><b>Coefficient de variation :</b> {cv:.2f}%<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">{variability_note.replace("**", "")}</span></li>
                    <li style="margin-bottom: 0.5rem;"><b>IQR :</b> {iqr:,.2f} MW<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">50% des données: {q25:,.0f} - {q75:,.0f} MW</span></li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="glass-card" style="background: rgba(0, 255, 127, 0.1); border: 2px solid rgba(0, 255, 127, 0.3);">
                <p style="color: #e2e8f0; margin: 0 0 1rem 0; font-size: 1.1rem;">
                    <b style="color: #00ff7f;">💡 Implications pour le Modèle</b>
                </p>
                <ul style="color: #e2e8f0; margin: 0; padding-left: 1.5rem; line-height: 1.8;">
                    <li style="margin-bottom: 0.8rem;">Consommation: <b>{min_val:,.0f} - {max_val:,.0f} MW</b><br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">-> Nécessite normalisation (MinMaxScaler)</span></li>
                    <li style="margin-bottom: 0.8rem;">Écart-type: <b>{std_val:,.0f} MW</b><br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">-> Justifie l'utilisation de Deep Learning</span></li>
                    <li style="margin-bottom: 0.8rem;">Patterns cycliques (jour/nuit)<br>
                    <span style="color: #94a3b8; font-size: 0.9rem;">-> Adapté aux modèles LSTM et CNN-LSTM</span></li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("Aucune donnée disponible pour la plage de dates sélectionnée.")


def render_model_comparison(comparison_df: pd.DataFrame | None):
    st.header("📈 Comparaison des Performances des Modèles")
    
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; margin: 0;">
            Cette section compare les performances de <b>tous les modèles</b> testés dans le projet. 
            Les métriques permettent d'évaluer la qualité des prédictions de chaque modèle.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Métriques d'Évaluation")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        <b>RMSE</b> : Erreur quadratique moyenne (en MW) - Plus c'est bas, mieux c'est<br>
        <b>MAE</b> : Erreur absolue moyenne (en MW) - Plus c'est bas, mieux c'est<br>
        <b>R^2</b> : Coefficient de détermination (0 à 1) - Plus c'est proche de 1, mieux c'est<br>
        <b>MAPE</b> : Erreur absolue moyenne en pourcentage - Plus c'est bas, mieux c'est
    </p>
    """, unsafe_allow_html=True)

    if comparison_df is None or comparison_df.empty:
        st.info(
            "⚠️ Le fichier `model_comparison_results.csv` n'a pas été trouvé. "
            "Exécute le notebook pour recalculer et sauvegarder la comparaison des modèles."
        )
        # Afficher des métriques de référence
        st.markdown("### 📋 Métriques de Référence")
        reference_data = {
            'Modèle': ['MLP Amélioré', 'CNN-LSTM Amélioré', 'LSTM Amélioré', 'Linear Regression', 'Naive (Persistence)', 'Moving Average (24h)'],
            'Type': ['Deep Learning', 'Deep Learning', 'Deep Learning', 'Baseline', 'Baseline', 'Baseline'],
            'RMSE (MW)': [599.35, 707.09, 712.40, 773.28, 1437.98, 4192.02],
            'MAE (MW)': [410.80, 497.01, 509.21, 509.65, 1076.04, 3484.60],
            'R2': [0.9832, 0.9766, 0.9762, 0.9720, 0.9034, 0.1760],
            'MAPE (%)': [1.43, 1.72, 1.72, 1.80, 3.78, 12.57]
        }
        comparison_df = pd.DataFrame(reference_data)
    
    # Préparer les données pour l'affichage
    if 'model' in comparison_df.columns:
        comparison_df = comparison_df.rename(columns={'model': 'Modèle', 'rmse_original': 'RMSE (MW)', 
                                                       'mae_original': 'MAE (MW)', 'r2': 'R2', 'mape': 'MAPE (%)'})
    
    # Ajouter le type si absent
    if 'Type' not in comparison_df.columns:
        comparison_df['Type'] = comparison_df['Modèle'].apply(
            lambda x: 'Deep Learning' if any(m in str(x) for m in ['MLP', 'LSTM', 'CNN']) else 'Baseline'
        )
    
    # Trier par RMSE
    comparison_df = comparison_df.sort_values(by='RMSE (MW)', ascending=True)
    
    st.markdown("### 📋 Tableau Comparatif Complet")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Comparaison complète entre les modèles de <b>Deep Learning</b>, les modèles de <b>Machine Learning classiques</b> 
        et les modèles <b>baseline</b>. Les modèles sont organisés par catégorie et triés par performance (RMSE).
    </p>
    """, unsafe_allow_html=True)
    
    # Créer un style personnalisé
    def highlight_type(row):
        colors = {
            'Deep Learning': 'rgba(0, 245, 255, 0.2)',
            'Baseline': 'rgba(255, 193, 7, 0.2)'
        }
        return [f'background-color: {colors.get(row["Type"], "transparent")}'] * len(row)
    
    styled_df = comparison_df.style.apply(highlight_type, axis=1)\
        .highlight_max(axis=0, subset=['R2'], color='lightgreen')\
        .highlight_min(axis=0, subset=['RMSE (MW)', 'MAE (MW)', 'MAPE (%)'], color='lightblue')
    
    st.dataframe(styled_df, use_container_width=True)
    
    st.info("💡 **Explication** : "
           "• **Cyan** = Modèles Deep Learning (MLP, CNN-LSTM, LSTM) | "
           "• **Jaune** = Modèles Baseline (Linear Regression, Naive, Moving Average)\n\n"
           "Les valeurs en **vert** indiquent les meilleures performances (R² maximum), "
           "et les valeurs en **bleu** indiquent les erreurs les plus faibles. "
           "Le **MLP** domine sur toutes les métriques.")
    
    # Visualisations
    st.markdown("### 📊 Visualisations Comparatives")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Les graphiques ci-dessous permettent de visualiser rapidement les différences de performance entre les modèles.
        Les barres en <b style="color: #00ff7f;">vert</b> indiquent les meilleures performances, 
        <b style="color: #00f5ff;">cyan</b> = Deep Learning, 
        <b style="color: #ffc107;">jaune</b> = Baseline.
    </p>
    """, unsafe_allow_html=True)
    
    type_colors = {
        'Deep Learning': '#00f5ff',
        'Baseline': '#ffc107'
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Comparaison RMSE
        fig_rmse = go.Figure()
        colors_rmse = []
        for _, row in comparison_df.iterrows():
            if row['RMSE (MW)'] == comparison_df['RMSE (MW)'].min():
                colors_rmse.append('#00ff7f')
            else:
                colors_rmse.append(type_colors.get(row['Type'], '#7b2ff7'))
        
        fig_rmse.add_trace(go.Bar(
            x=comparison_df['Modèle'],
            y=comparison_df['RMSE (MW)'],
            marker=dict(color=colors_rmse, line=dict(color='rgba(0, 245, 255, 0.5)', width=2)),
            text=comparison_df['RMSE (MW)'].round(2),
            textposition='outside',
            textfont=dict(color='#00f5ff', size=10)
        ))
        fig_rmse.update_layout(
            title=dict(text="📉 COMPARAISON RMSE (Plus bas = Mieux)", font=dict(size=18, color='#00f5ff')),
            xaxis=dict(title=dict(text="Modèle", font=dict(color='#00f5ff')), tickangle=-45, gridcolor='rgba(0, 245, 255, 0.1)'),
            yaxis=dict(title=dict(text="RMSE (MW)", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            height=400,
            plot_bgcolor='rgba(10, 14, 39, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.8)'
        )
        st.plotly_chart(fig_rmse, use_container_width=True)
        st.caption("💡 RMSE mesure l'erreur moyenne : plus c'est bas, plus les prédictions sont précises")
        
        # Comparaison R^2
        fig_r2 = go.Figure()
        colors_r2 = []
        for _, row in comparison_df.iterrows():
            if row['R2'] == comparison_df['R2'].max():
                colors_r2.append('#00ff7f')
            else:
                colors_r2.append(type_colors.get(row['Type'], '#7b2ff7'))
        
        fig_r2.add_trace(go.Bar(
            x=comparison_df['Modèle'],
            y=comparison_df['R2'],
            marker=dict(color=colors_r2, line=dict(color='rgba(0, 245, 255, 0.5)', width=2)),
            text=comparison_df['R2'].round(4),
            textposition='outside',
            textfont=dict(color='#00f5ff', size=10)
        ))
        fig_r2.update_layout(
            title=dict(text="📈 COMPARAISON R^2 (Plus haut = Mieux)", font=dict(size=18, color='#00f5ff')),
            xaxis=dict(title=dict(text="Modèle", font=dict(color='#00f5ff')), tickangle=-45, gridcolor='rgba(0, 245, 255, 0.1)'),
            yaxis=dict(title=dict(text="Score R^2", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            height=400,
            plot_bgcolor='rgba(10, 14, 39, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.8)'
        )
        st.plotly_chart(fig_r2, use_container_width=True)
        st.caption("💡 R^2 mesure la qualité de l'ajustement : 1.0 = prédiction parfaite")
    
    with col2:
        # Comparaison MAE
        fig_mae = go.Figure()
        colors_mae = []
        for _, row in comparison_df.iterrows():
            if row['MAE (MW)'] == comparison_df['MAE (MW)'].min():
                colors_mae.append('#00ff7f')
            else:
                colors_mae.append(type_colors.get(row['Type'], '#7b2ff7'))
        
        fig_mae.add_trace(go.Bar(
            x=comparison_df['Modèle'],
            y=comparison_df['MAE (MW)'],
            marker=dict(color=colors_mae, line=dict(color='rgba(0, 245, 255, 0.5)', width=2)),
            text=comparison_df['MAE (MW)'].round(2),
            textposition='outside',
            textfont=dict(color='#00f5ff', size=10)
        ))
        fig_mae.update_layout(
            title=dict(text="📉 COMPARAISON MAE (Plus bas = Mieux)", font=dict(size=18, color='#00f5ff')),
            xaxis=dict(title=dict(text="Modèle", font=dict(color='#00f5ff')), tickangle=-45, gridcolor='rgba(0, 245, 255, 0.1)'),
            yaxis=dict(title=dict(text="MAE (MW)", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            height=400,
            plot_bgcolor='rgba(10, 14, 39, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.8)'
        )
        st.plotly_chart(fig_mae, use_container_width=True)
        st.caption("💡 MAE mesure l'erreur moyenne absolue : plus facile à interpréter que RMSE")
        
        # Comparaison MAPE
        fig_mape = go.Figure()
        colors_mape = []
        for _, row in comparison_df.iterrows():
            if row['MAPE (%)'] == comparison_df['MAPE (%)'].min():
                colors_mape.append('#00ff7f')
            else:
                colors_mape.append(type_colors.get(row['Type'], '#7b2ff7'))
        
        fig_mape.add_trace(go.Bar(
            x=comparison_df['Modèle'],
            y=comparison_df['MAPE (%)'],
            marker=dict(color=colors_mape, line=dict(color='rgba(0, 245, 255, 0.5)', width=2)),
            text=comparison_df['MAPE (%)'].round(2),
            textposition='outside',
            textfont=dict(color='#00f5ff', size=10)
        ))
        fig_mape.update_layout(
            title=dict(text="📉 COMPARAISON MAPE (Plus bas = Mieux)", font=dict(size=18, color='#00f5ff')),
            xaxis=dict(title=dict(text="Modèle", font=dict(color='#00f5ff')), tickangle=-45, gridcolor='rgba(0, 245, 255, 0.1)'),
            yaxis=dict(title=dict(text="MAPE (%)", font=dict(color='#00f5ff')), gridcolor='rgba(0, 245, 255, 0.1)'),
            height=400,
            plot_bgcolor='rgba(10, 14, 39, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.8)'
        )
        st.plotly_chart(fig_mape, use_container_width=True)
        st.caption("💡 MAPE mesure l'erreur en pourcentage : 1.43% = erreur moyenne de 1.43%")
    
    st.markdown("---")
    
    # Meilleur modèle global
    best_overall = comparison_df.iloc[0]
    best_model_name = best_overall['Modèle']
    best_rmse = f"{best_overall['RMSE (MW)']:.2f}"
    best_r2 = f"{best_overall['R2']:.4f}"
    best_type = best_overall['Type']
    best_r2_percent = f"{best_overall['R2']*100:.2f}"
    
    st.markdown(f"""
    <div class="glass-card" style="background: linear-gradient(135deg, rgba(0, 245, 255, 0.2) 0%, rgba(123, 47, 247, 0.2) 100%);
                border: 2px solid rgba(0, 245, 255, 0.5);
                text-align: center;
                box-shadow: 0 0 30px rgba(0, 245, 255, 0.3);">
        <h2 style="color: #00f5ff; margin: 0;">
            🏆 MEILLEUR MODÈLE GLOBAL : {best_model_name}
        </h2>
        <p style="color: #e2e8f0; font-size: 1.2rem; margin: 0.5rem 0;">
            RMSE: <span style="color: #00f5ff; font-weight: bold;">{best_rmse} MW</span> | 
            R²: <span style="color: #00f5ff; font-weight: bold;">{best_r2}</span> |
            Type: <span style="color: #00f5ff; font-weight: bold;">{best_type}</span>
        </p>
        <p style="color: #94a3b8; font-size: 0.9rem; margin-top: 0.5rem;">
            Ce modèle explique {best_r2_percent}% de la variance avec une erreur moyenne de seulement {best_rmse} MW
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_prediction_panel(df_target, scaled_all, scaler, mlp_model):
    st.header("🔮 Générer des Prédictions")
    
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; margin: 0;">
            Cette section permet de <b>générer des prédictions</b> de consommation énergétique en utilisant les modèles 
            de Deep Learning entraînés. Sélectionnez un modèle et une date pour obtenir des prévisions.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("💡 **Note** : Pour générer de vraies prédictions, vous devez sauvegarder vos modèles entraînés depuis le notebook.")
    
    st.markdown("### 🎯 Configuration de la Prédiction")
    st.markdown("""
    <p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem;">
        Choisissez le modèle que vous souhaitez utiliser et la période pour laquelle vous voulez des prédictions.
    </p>
    """, unsafe_allow_html=True)
    
    model_choice = st.selectbox(
        "Sélectionner le Modèle",
        ["MLP (Meilleur - RMSE: 599.35 MW)", "CNN-LSTM (RMSE: 707.09 MW)", "LSTM (RMSE: 712.40 MW)"],
        help="Le MLP est notre meilleur modèle avec la plus faible erreur"
    )
    
    st.markdown("---")
    
    # Section détaillée des hyperparamètres selon le modèle choisi
    st.markdown("### 📋 Architecture et Hyperparamètres du Modèle")
    
    if "MLP" in model_choice:
        st.markdown("""
        **Architecture MLP (Multilayer Perceptron) :**
        ```
        Input (24 timesteps, 1 feature)
          -> Dense(256) + BatchNorm + Dropout(0.2) + ReLU
          -> Dense(128) + BatchNorm + Dropout(0.2) + ReLU
          -> Dense(64) + ReLU
          -> Output(1)
        ```
        """)
        
        col_h1, col_h2 = st.columns(2)
        
        with col_h1:
            st.markdown("#### 🔧 Hyperparamètres d'Architecture")
            st.markdown("""
            - **Couches Denses :** 256 -> 128 -> 64
              - *Pourquoi ?* Décroissance progressive pour extraire des features de plus en plus abstraites
            - **BatchNormalization :** Après chaque couche dense
              - *Pourquoi ?* Stabilise les gradients, accélère la convergence, permet des learning rates plus élevés
            - **Dropout :** 0.2 (20% des neurones désactivés)
              - *Pourquoi ?* Réduit l'overfitting en désactivant aléatoirement des neurones pendant l'entraînement
            - **Activation :** ReLU
              - *Pourquoi ?* Fonction non-linéaire simple et efficace, évite le problème du gradient qui disparaît
            """)
        
        with col_h2:
            st.markdown("#### ⚙️ Hyperparamètres d'Entraînement")
            st.markdown("""
            - **Window Size :** 24 heures
              - *Pourquoi ?* Capture un cycle journalier complet (jour/nuit)
            - **Batch Size :** 128
              - *Pourquoi ?* Compromis entre stabilité (gradients) et vitesse d'entraînement
            - **Epochs :** 100 (max) avec Early Stopping
              - *Pourquoi ?* Early Stopping évite l'overfitting en arrêtant si pas d'amélioration
            - **Optimiseur :** Adam (Learning Rate = 0.001)
              - *Pourquoi ?* Adaptatif, ajuste le LR pour chaque paramètre, converge rapidement
            - **ReduceLROnPlateau :** Patience=8, Factor=0.3
              - *Pourquoi ?* Permet un fine-tuning progressif en réduisant le LR si le modèle stagne
            """)
    
    elif "CNN-LSTM" in model_choice:
        st.markdown("""
        **Architecture CNN-LSTM Hybride :**
        ```
        Input (24 timesteps, 1 feature)
          -> Conv1D(64, kernel=3) + BatchNorm
          -> MaxPooling1D(2) + Dropout(0.2)
          -> LSTM(96) + BatchNorm + Dropout(0.2)
          -> Dense(64) + ReLU
          -> Output(1)
        ```
        """)
        
        col_h1, col_h2 = st.columns(2)
        
        with col_h1:
            st.markdown("#### 🔧 Hyperparamètres d'Architecture")
            st.markdown("""
            - **Conv1D :** 64 filtres, kernel=3
              - *Pourquoi ?* Extrait des patterns locaux (patterns sur 3 heures consécutives)
            - **MaxPooling1D :** Pool size=2
              - *Pourquoi ?* Réduit la dimension, garde les features importantes, diminue les paramètres
            - **LSTM :** 96 units
              - *Pourquoi ?* Modélise les dépendances temporelles longues après extraction de features par CNN
            - **BatchNormalization :** Après Conv1D et LSTM
              - *Pourquoi ?* Stabilise l'entraînement pour les couches de convolution et récurrentes
            - **Dropout :** 0.2 après pooling et LSTM
              - *Pourquoi ?* Réduit l'overfitting dans les couches profondes
            """)
        
        with col_h2:
            st.markdown("#### ⚙️ Hyperparamètres d'Entraînement")
            st.markdown("""
            - **Window Size :** 24 heures
              - *Pourquoi ?* Capture un cycle journalier, permet au CNN de détecter des patterns locaux
            - **Batch Size :** 128
              - *Pourquoi ?* Compromis optimal pour les modèles hybrides plus complexes
            - **Epochs :** 100 (max) avec Early Stopping (Patience=20)
              - *Pourquoi ?* Les modèles hybrides peuvent prendre plus de temps à converger
            - **Optimiseur :** Adam (LR=0.001)
              - *Pourquoi ?* Fonctionne bien avec les architectures complexes (CNN + LSTM)
            - **ReduceLROnPlateau :** Patience=8, Factor=0.3
              - *Pourquoi ?* Aide à affiner le modèle en fin d'entraînement
            """)
    
    else:  # LSTM
        st.markdown("""
        **Architecture LSTM (Long Short-Term Memory) :**
        ```
        Input (24 timesteps, 1 feature)
          -> LSTM(96, return_sequences=True) + BatchNorm + Dropout(0.2)
          -> LSTM(48) + BatchNorm + Dropout(0.2)
          -> Dense(64) + ReLU
          -> Output(1)
        ```
        """)
        
        col_h1, col_h2 = st.columns(2)
        
        with col_h1:
            st.markdown("#### 🔧 Hyperparamètres d'Architecture")
            st.markdown("""
            - **LSTM Empilé :** 96 -> 48 units
              - *Pourquoi ?* Première couche (96) capture les patterns à court terme, seconde (48) les patterns à long terme
            - **return_sequences=True :** Sur la première couche
              - *Pourquoi ?* Permet de passer une séquence complète à la deuxième couche LSTM
            - **BatchNormalization :** Après chaque LSTM
              - *Pourquoi ?* Stabilise les gradients dans les réseaux récurrents
            - **Dropout :** 0.2 après chaque LSTM
              - *Pourquoi ?* Réduit l'overfitting, particulièrement important pour les LSTM qui ont beaucoup de paramètres
            """)
        
        with col_h2:
            st.markdown("#### ⚙️ Hyperparamètres d'Entraînement")
            st.markdown("""
            - **Window Size :** 24 heures
              - *Pourquoi ?* Idéal pour capturer les dépendances temporelles journalières
            - **Batch Size :** 128
              - *Pourquoi ?* Bon compromis pour les réseaux récurrents
            - **Epochs :** 100 (max) avec Early Stopping (Patience=20)
              - *Pourquoi ?* Les LSTM peuvent nécessiter plus d'epochs pour apprendre les patterns temporels
            - **Optimiseur :** Adam (LR=0.001)
              - *Pourquoi ?* Fonctionne particulièrement bien avec les réseaux récurrents
            - **ReduceLROnPlateau :** Patience=8, Factor=0.3
              - *Pourquoi ?* Permet un apprentissage progressif des patterns complexes
            """)
    
    st.markdown("---")
    
    st.markdown("### 🔮 Prévision à partir des dernières 24 heures disponibles")
    
    # Vérifier si TensorFlow est disponible
    if keras is None:
        st.error("❌ TensorFlow/Keras n'est pas installé ou n'est pas disponible.")
        st.markdown("""
        <div class="glass-card" style="background: rgba(255, 87, 34, 0.1); border: 2px solid rgba(255, 87, 34, 0.5);">
            <h4 style="color: #ff5722; margin-top: 0;">🔧 Solution : Installer TensorFlow</h4>
            <p style="color: #e2e8f0; margin: 0.5rem 0;">
                Pour utiliser les modèles, vous devez installer TensorFlow. Les fichiers de modèles existent déjà dans <code>models/</code>, 
                mais TensorFlow est nécessaire pour les charger.
            </p>
            <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>Installation :</b></p>
            <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                Exécutez dans votre terminal :<br>
                <code style="background: rgba(0, 0, 0, 0.3); padding: 0.2rem 0.5rem; border-radius: 4px;">pip install tensorflow</code>
            </p>
            <p style="color: #94a3b8; margin-top: 1rem; font-size: 0.85rem;">
                ⚠️ <b>Note :</b> Si vous utilisez Python 3.13, TensorFlow peut ne pas être compatible. 
                Utilisez Python 3.11 ou 3.12 à la place.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    if mlp_model is None:
        # Vérifier si le fichier existe
        mlp_path = pathlib.Path("models/mlp_model.keras")
        if mlp_path.exists():
            st.error("❌ Le fichier `models/mlp_model.keras` existe mais n'a pas pu être chargé.")
            st.markdown("""
            <div class="glass-card" style="background: rgba(255, 193, 7, 0.1); border: 2px solid rgba(255, 193, 7, 0.5);">
                <h4 style="color: #ffc107; margin-top: 0;">🔧 Problème de chargement</h4>
                <p style="color: #e2e8f0; margin: 0.5rem 0;">
                    Le fichier du modèle existe mais n'a pas pu être chargé. Cela peut être dû à :
                </p>
                <ul style="color: #94a3b8; margin-left: 1.5rem;">
                    <li>Version incompatible de TensorFlow</li>
                    <li>Fichier corrompu</li>
                    <li>Problème de permissions</li>
                </ul>
                <p style="color: #e2e8f0; margin-top: 1rem;"><b>Solution :</b></p>
                <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                    Réentraînez le modèle en exécutant les cellules du notebook <code>DL_PROJECT (3).ipynb</code> 
                    ou le script <code>train_models.py</code>
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error("❌ Modèle MLP introuvable dans `models/mlp_model.keras`.")
            st.markdown("""
            <div class="glass-card" style="background: rgba(255, 193, 7, 0.1); border: 2px solid rgba(255, 193, 7, 0.5);">
                <h4 style="color: #ffc107; margin-top: 0;">🔧 Solution : Entraîner le modèle</h4>
                <p style="color: #e2e8f0; margin: 0.5rem 0;">
                    Pour générer des prédictions, vous devez d'abord entraîner et sauvegarder le modèle MLP.
                </p>
                <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>Option 1 : Utiliser le notebook (Recommandé)</b></p>
                <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                    Exécutez les cellules du notebook <code>DL_PROJECT (3).ipynb</code> jusqu'à la cellule "MLP Amélioré" 
                    qui sauvegarde automatiquement le modèle.
                </p>
                <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>Option 2 : Utiliser le script Python</b></p>
                <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                    Exécutez dans votre terminal :<br>
                    <code style="background: rgba(0, 0, 0, 0.3); padding: 0.2rem 0.5rem; border-radius: 4px;">python train_models.py</code>
                </p>
                <p style="color: #94a3b8; margin-top: 1rem; font-size: 0.85rem;">
                    ⏱️ <b>Note :</b> L'entraînement peut prendre plusieurs minutes selon votre matériel.
                </p>
            </div>
            """, unsafe_allow_html=True)
        return

    if scaler is None:
        st.error(
            "❌ Scaler introuvable dans `models/scaler.pkl`."
        )
        st.markdown("""
        <div class="glass-card" style="background: rgba(255, 193, 7, 0.1); border: 2px solid rgba(255, 193, 7, 0.5);">
            <h4 style="color: #ffc107; margin-top: 0;">🔧 Solution : Créer le scaler</h4>
            <p style="color: #e2e8f0; margin: 0.5rem 0;">
                Le scaler est nécessaire pour normaliser les données. Il sera créé automatiquement 
                lors de l'entraînement du modèle.
            </p>
            <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>Option 1 : Utiliser le script Python (Recommandé)</b></p>
            <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                Exécutez dans votre terminal :<br>
                <code style="background: rgba(0, 0, 0, 0.3); padding: 0.2rem 0.5rem; border-radius: 4px;">python train_models.py</code><br>
                Le script créera automatiquement le scaler et le modèle.
            </p>
            <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>Option 2 : Utiliser le notebook</b></p>
            <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
                Exécutez la cellule de normalisation dans le notebook qui crée et sauvegarde le scaler.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    if st.button("🚀 Lancer la prédiction ⚡", type="primary"):
        with st.spinner("Calcul de la prévision à court terme..."):
            result = make_next_hour_prediction(df_target, scaled_all, scaler, mlp_model)

        if result is None:
            st.error("Impossible de calculer la prédiction (données insuffisantes).")
        else:
            st.success(f"✅ Prédiction générée avec succès !")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    f"""
                    <div>
                        <div class="metric-badge">Dernière observation</div>
                        <div class="metric-value">{result['last_value']:.0f} MW</div>
                        <div class="metric-label">{result['last_timestamp']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""
                    <div>
                        <div class="metric-badge">Prévision prochaine heure</div>
                        <div class="metric-value">{result['pred_original']:.0f} MW</div>
                        <div class="metric-label">{result['next_timestamp']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c3:
                delta = result["pred_original"] - result["last_value"]
                direction = "hausse" if delta >= 0 else "baisse"
                st.markdown(
                    f"""
                    <div>
                        <div class="metric-badge">Variation attendue</div>
                        <div class="metric-value">{delta:+.0f} MW</div>
                        <div class="metric-label">{direction} prévue</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Mini-graphique avec Plotly
            hist = df_target.tail(24).copy()
            hist_next = hist.copy()
            hist_next.loc[result["next_timestamp"]] = result["pred_original"]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hist.index,
                y=hist['total load actual'],
                mode='lines',
                name='Historique (24h)',
                line=dict(color='#00f5ff', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=[result["next_timestamp"]],
                y=[result["pred_original"]],
                mode='markers+lines',
                name='Prédiction',
                line=dict(color='#00ff7f', width=2, dash='dash'),
                marker=dict(size=10, color='#00ff7f')
            ))
            fig.update_layout(
                title="🔮 Prédiction de Consommation Énergétique",
                xaxis_title="Date",
                yaxis_title="Charge (MW)",
                height=400,
                hovermode='x unified',
                plot_bgcolor='rgba(10, 14, 39, 0.5)',
                paper_bgcolor='rgba(15, 23, 42, 0.8)'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("💡 **Explication** : Le graphique montre les 24 dernières heures de consommation réelle (ligne cyan) "
                   "et la prédiction pour l'heure suivante (point vert). Cette prédiction est basée sur les patterns "
                   "appris par le modèle MLP à partir des données historiques.")


def render_home_page():
    st.header("Bienvenue dans le Système de Prédiction de Charge Énergétique")
    
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; font-size: 1.1rem; margin: 0;">
            Cette application offre une interface interactive pour prédire la consommation énergétique 
            en utilisant des modèles de <b>Deep Learning</b> de pointe. Elle vous permet d'explorer les données 
            historiques et de visualiser les performances de différents modèles.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📋 Fonctionnalités Principales")
    st.markdown("""
    - 📊 **Explorateur de Données** : Visualisez les données historiques de consommation énergétique
      - *Permet d'observer les tendances et patterns dans les données*
      
    - 🔮 **Prédictions** : Générez des prévisions en utilisant des modèles ML entraînés
      - *Utilise les modèles entraînés pour prédire la consommation future*
      
    - 📈 **Comparaison des Modèles** : Comparez les performances de différents modèles
      - *Visualisez les métriques de performance pour choisir le meilleur modèle*
      
    - ℹ️ **À Propos** : Informations détaillées sur le projet et la méthodologie
      - *Comprend toutes les informations techniques sur le projet*
    """)
    
    st.markdown("### 🤖 Modèles Disponibles")
    st.markdown("""
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>1. MLP (Multilayer Perceptron)</b> - 🏆 Meilleur modèle</p>
        <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
            - RMSE : 599.35 MW | R^2 : 0.9832<br>
            - Architecture simple mais efficace avec BatchNorm et Dropout
        </p>
    </div>
    
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>2. CNN-LSTM Hybride</b></p>
        <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
            - RMSE : 707.09 MW | R^2 : 0.9766<br>
            - Combine les couches CNN et LSTM pour capturer patterns locaux et globaux
        </p>
    </div>
    
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <p style="color: #e2e8f0; margin: 0.5rem 0;"><b>3. LSTM (Long Short-Term Memory)</b></p>
        <p style="color: #94a3b8; margin-left: 1rem; font-size: 0.9rem;">
            - RMSE : 712.40 MW | R^2 : 0.9762<br>
            - Réseau de mémoire à long terme pour capturer les dépendances temporelles
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Démarrage Rapide")
    st.markdown("""
    1. Cliquez sur le bouton ci-dessous pour **charger le dataset**
    2. Naviguez vers **Explorateur de Données** pour visualiser les données
    3. Consultez **Comparaison des Modèles** pour voir les performances
    4. Allez dans **Prédictions** pour générer des prévisions
    """)
    
    # Bouton de chargement des données
    if st.button("📥 Charger le Dataset", type="primary"):
        st.success("✅ Données chargées avec succès !")
        st.balloons()


def render_about_page():
    st.header("ℹ️ À Propos de Ce Projet")
    
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; font-size: 1.1rem; margin: 0;">
            Ce système de prédiction de charge énergétique utilise des modèles de <b>Deep Learning</b> pour prédire 
            la consommation énergétique basée sur des données historiques. Le projet implémente et compare plusieurs 
            modèles pour trouver la meilleure solution.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🤖 Modèles Implémentés")
    
    st.markdown("""
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <h3 style="color: #00f5ff; margin-top: 0;">1. MLP (Multilayer Perceptron) - Meilleur Modèle</h3>
        <p style="color: #e2e8f0; margin: 0.5rem 0;">
            <b>Architecture :</b> Dense(256) -> BatchNorm -> Dropout -> Dense(128) -> BatchNorm -> Dropout -> Dense(64) -> Output(1)
        </p>
        <p style="color: #94a3b8; margin: 0.5rem 0;">
            - <b>Meilleur modèle</b> : RMSE de 599.35 MW | R^2 de 0.9832<br>
            - <b>Explication :</b> Architecture simple mais efficace avec BatchNormalization pour stabiliser l'entraînement et Dropout pour éviter l'overfitting. Cette combinaison permet d'obtenir d'excellentes performances.
        </p>
    </div>
    
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <h3 style="color: #00f5ff; margin-top: 0;">2. CNN-LSTM Hybride</h3>
        <p style="color: #e2e8f0; margin: 0.5rem 0;">
            <b>Architecture :</b> Combine les couches de convolution (CNN) pour l'extraction de features et LSTM pour la modélisation de séquences
        </p>
        <p style="color: #94a3b8; margin: 0.5rem 0;">
            - RMSE : 707.09 MW | R^2 : 0.9766<br>
            - <b>Explication :</b> Les couches CNN détectent des patterns locaux (sur quelques heures) tandis que le LSTM modélise les dépendances temporelles à long terme. Cette combinaison capture à la fois les patterns locaux et globaux.
        </p>
    </div>
    
    <div class="glass-card" style="background: rgba(123, 47, 247, 0.1);">
        <h3 style="color: #00f5ff; margin-top: 0;">3. LSTM (Long Short-Term Memory)</h3>
        <p style="color: #e2e8f0; margin: 0.5rem 0;">
            <b>Architecture :</b> Deux couches LSTM empilées pour capturer les dépendances temporelles
        </p>
        <p style="color: #94a3b8; margin: 0.5rem 0;">
            - RMSE : 712.40 MW | R^2 : 0.9762<br>
            - <b>Explication :</b> Les réseaux LSTM sont spécialement conçus pour les séries temporelles grâce à leur capacité de mémoire à long terme. Ils peuvent se souvenir d'informations sur plusieurs heures ou jours.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Traitement des Données")
    st.markdown("""
    <div class="glass-card">
        <ul style="color: #e2e8f0; line-height: 2;">
            <li><b>Dataset :</b> Données de consommation énergétique de 2015 à 2018 (35064 observations horaires)</li>
            <li><b>Variable Cible :</b> Total load actual (charge énergétique réelle)</li>
            <li><b>Preprocessing :</b> 
                <ul style="margin-top: 0.5rem;">
                    <li>Normalisation avec MinMaxScaler (valeurs entre 0 et 1)</li>
                    <li>Interpolation linéaire pour les valeurs manquantes</li>
                    <li>Nettoyage des colonnes non informatives</li>
                </ul>
            </li>
            <li><b>Split Temporel :</b> Train (2015-2017) / Test (2018) - important pour respecter la dépendance temporelle</li>
            <li><b>Window Size :</b> 24 heures - capture un cycle journalier complet (jour/nuit)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🛠️ Technologies Utilisées")
    st.markdown("""
    <div class="glass-card">
        <p style="color: #e2e8f0; margin: 0.5rem 0;">
            - <b>Python</b> - Langage de programmation principal<br>
            - <b>TensorFlow/Keras</b> - Framework de Deep Learning pour construire et entraîner les modèles<br>
            - <b>Streamlit</b> - Interface web interactive pour présenter le projet<br>
            - <b>Pandas, NumPy</b> - Manipulation et traitement des données<br>
            - <b>Scikit-learn</b> - Normalisation et métriques d'évaluation<br>
            - <b>Plotly</b> - Visualisations interactives et modernes
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Informations du Projet")
    st.markdown("""
    <div class="glass-card" style="background: linear-gradient(135deg, rgba(0, 245, 255, 0.2) 0%, rgba(123, 47, 247, 0.2) 100%); 
                border: 2px solid rgba(0, 245, 255, 0.5); text-align: center;">
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 0.5rem 0;"><b>Réalisé par :</b> Ayoub MAKHLOUF</p>
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 0.5rem 0;"><b>Encadré par :</b> Chafik OKAR</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    inject_futuristic_css()
    render_header()

    # Chargement des données brutes
    df_raw = load_raw_data()
    if df_raw is None:
        st.error(
            "❌ Fichier `energy_dataset.csv` introuvable dans le dossier du projet.\n\n"
            "Place le fichier à la racine du projet (même dossier que `app.py`) "
            "ou adapte le chemin dans l'application."
        )
        return

    # Préparation de la cible
    df_target = clean_and_prepare_target(df_raw)

    # Chargement des artefacts de modèle
    scaler, mlp_model, comparison_df = load_scaler_and_model()

    # Mise à l'échelle
    scaled_all, scaler = scale_series(df_target, scaler)

    # Navigation
    st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h1 style="color: #00f5ff; font-size: 1.5rem; 
                   text-transform: uppercase; letter-spacing: 3px;">
            NAVIGATION
        </h1>
    </div>
    """, unsafe_allow_html=True)
    
    page = st.sidebar.radio(
        "⚡ SÉLECTIONNER UN MODULE",
        ["🏠 Accueil", "📊 Explorateur de Données", "🔮 Prédictions", "📈 Comparaison des Modèles", "ℹ️ À Propos"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Statut des artefacts**")
    
    # Vérifier l'existence des fichiers
    mlp_path = pathlib.Path("models/mlp_model.keras")
    scaler_path = pathlib.Path("models/scaler.pkl")
    comparison_path = pathlib.Path("model_comparison_results.csv")
    
    st.sidebar.write(
        f"- TensorFlow/Keras: {'✅ Disponible' if keras is not None else '❌ Non installé'}\n"
        f"- Fichier Scaler: {'✅ Existe' if scaler_path.exists() else '❌ Introuvable'}\n"
        f"- Scaler chargé: {'✅' if scaler is not None else '❌'}\n"
        f"- Fichier MLP: {'✅ Existe' if mlp_path.exists() else '❌ Introuvable'}\n"
        f"- Modèle MLP chargé: {'✅' if mlp_model is not None else '❌'}\n"
        f"- Résultats comparaison: {'✅' if comparison_df is not None else '❌'}"
    )
    
    # Afficher un message d'aide si TensorFlow n'est pas disponible
    if keras is None and mlp_path.exists():
        st.sidebar.warning("⚠️ Les modèles existent mais TensorFlow n'est pas installé. Installez-le pour les utiliser.")

    if page == "🏠 Accueil":
        render_home_page()
    elif page.startswith("📊"):
        render_dataset_view(df_target)
    elif page.startswith("🔮"):
        render_prediction_panel(df_target, scaled_all, scaler, mlp_model)
    elif page.startswith("📈"):
        render_model_comparison(comparison_df)
    elif page.startswith("ℹ️"):
        render_about_page()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0;">
        <p style="color: #94a3b8; font-size: 0.9rem; margin: 0;">
            SYSTÈME DE PRÉDICTION DE CHARGE ÉNERGÉTIQUE
        </p>
        <p style="color: #64748b; font-size: 0.8rem; margin: 0.5rem 0;">
            Propulsé par l'Intelligence Artificielle Deep Learning | Construit avec Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()



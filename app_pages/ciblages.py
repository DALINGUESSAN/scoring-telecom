import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from scoree_core import TARGET
from scoree_shared import require_analysis


analysis = require_analysis()
st.title("Scoring 2026 et décision de campagne")
st.write(
    "Classez les clients 2026 par score, choisissez une taille de campagne "
    "et estimez le gain net sous des hypothèses métier modifiables."
)

scored = analysis["scored_application"].sort_values(
    "score", ascending=False
).reset_index(drop=True)
sample_size = len(scored)
if sample_size == 0:
    st.error("La base 2026 ne contient aucun client après nettoyage.")
    st.stop()

psi_value = analysis["psi"]
if psi_value < 0.10:
    psi_status = "Distribution stable"
elif psi_value < 0.25:
    psi_status = "Dérive modérée, à surveiller"
else:
    psi_status = "Dérive importante, réévaluer le modèle"

first, second, third = st.columns(3)
first.metric("Modèle utilisé", analysis["best_model_name"])
second.metric("PSI test 2025 → 2026", f"{psi_value:.3f}", psi_status)
third.metric("Clients scorés", f"{sample_size:,}".replace(",", " "))

st.subheader("Distribution des scores")
score_data = pd.concat(
    [
        pd.DataFrame(
            {
                "Score": analysis["best_test_scores"],
                "Population": "Test 2025",
            }
        ),
        pd.DataFrame(
            {"Score": scored["score"], "Population": "Application 2026"}
        ),
    ],
    ignore_index=True,
)
distribution = px.histogram(
    score_data,
    x="Score",
    color="Population",
    histnorm="probability density",
    barmode="overlay",
    opacity=0.55,
    nbins=40,
    color_discrete_map={
        "Test 2025": "#31688e",
        "Application 2026": "#d1495b",
    },
)
distribution.update_layout(legend_title=None)
st.plotly_chart(distribution, width="stretch")
st.caption(
    "Repères PSI : < 0,10 stable; 0,10–0,25 à surveiller; > 0,25 dérive "
    "significative. Le PSI compare des distributions, pas des taux de résiliation."
)

st.subheader("Taille de campagne")
campaign_size = st.slider(
    "Nombre de clients à contacter",
    min_value=1,
    max_value=sample_size,
    value=min(2_000, sample_size),
    step=1,
)
selection = scored.head(campaign_size)
expected_churn = float(selection["score"].sum())
average_risk = float(selection["score"].mean())
first, second, third = st.columns(3)
first.metric("Clients retenus", f"{campaign_size:,}".replace(",", " "))
second.metric("Résiliations attendues*", f"{expected_churn:,.0f}".replace(",", " "))
third.metric("Score moyen cible", f"{average_risk:.1%}")
st.caption(
    "* Somme des scores prédits, interprétable comme un nombre attendu "
    "uniquement si les probabilités sont bien calibrées."
)

st.subheader("Hypothèses économiques")
gain_column, cost_column, efficiency_column = st.columns(3)
with gain_column:
    retention_value = st.number_input(
        "Gain d’une résiliation évitée (€)",
        min_value=0.0,
        value=150.0,
        step=10.0,
    )
with cost_column:
    contact_cost = st.number_input(
        "Coût d’un contact (€)",
        min_value=0.0,
        value=5.0,
        step=1.0,
    )
with efficiency_column:
    campaign_efficiency_pct = st.slider(
        "Efficacité de la campagne",
        min_value=0,
        max_value=100,
        value=100,
        step=5,
        format="%d%%",
    )
campaign_efficiency = campaign_efficiency_pct / 100

sorted_scores = scored["score"].to_numpy()
cumulative_expected = np.concatenate(([0.0], np.cumsum(sorted_scores)))
sizes = np.arange(sample_size + 1)
net_gain = (
    retention_value * campaign_efficiency * cumulative_expected
    - contact_cost * sizes
)
optimal_size = int(sizes[np.argmax(net_gain)])
optimal_gain = float(net_gain.max())

first, second = st.columns(2)
first.metric(
    "Taille optimale estimée",
    f"{optimal_size:,} clients".replace(",", " "),
)
second.metric(
    "Gain net estimé",
    f"{optimal_gain:,.0f} €".replace(",", " "),
    help="Optimum calculé sur les hypothèses saisies, en incluant la campagne vide.",
)
gain_curve = pd.DataFrame(
    {
        "Clients ciblés": sizes,
        "Gain net (€)": net_gain,
    }
)
chart = px.line(
    gain_curve,
    x="Clients ciblés",
    y="Gain net (€)",
    title="Gain net attendu selon la taille de campagne",
)
chart.add_vline(
    x=optimal_size,
    line_dash="dash",
    line_color="#d1495b",
    annotation_text=f"Optimum : {optimal_size:,}".replace(",", " "),
)
st.plotly_chart(chart, width="stretch")
st.warning(
    "Les montants et l’efficacité sont des hypothèses. Remplacez-les par des "
    "valeurs métier validées; le résultat dépend aussi du calibrage des scores."
)

st.subheader("Scénarios de campagne")
scenario_sizes = sorted(
    {
        min(sample_size, size)
        for size in (500, 1_000, 2_000, 5_000, 10_000, 20_000)
        if size > 0
    }
)
scenarios = []
for size in scenario_sizes:
    top_scores = scored.head(size)["score"]
    scenarios.append(
        {
            "Clients ciblés": size,
            "Résiliations attendues*": top_scores.sum(),
            "Taux moyen cible": top_scores.mean(),
            "Gain net estimé (€)": (
                retention_value * campaign_efficiency * top_scores.sum()
                - contact_cost * size
            ),
        }
    )
st.dataframe(
    pd.DataFrame(scenarios),
    width="stretch",
    hide_index=True,
    column_config={
        "Taux moyen cible": st.column_config.NumberColumn(format="%.1f%%"),
        "Gain net estimé (€)": st.column_config.NumberColumn(format="localized"),
    },
)

st.subheader("Clients les mieux classés")
preview = scored.head(100).copy()
preview["score"] = preview["score"].round(5)
st.dataframe(preview, width="stretch", hide_index=True)
st.download_button(
    "Télécharger la liste de ciblage (CSV)",
    data=selection.to_csv(index=False, sep=";", encoding="utf-8-sig"),
    file_name="ciblage_telecom_2026.csv",
    mime="text/csv",
    icon=":material/download:",
)

historical = analysis["historical"]
observed_rate = historical[TARGET].mean()
predicted_hist_rate = (
    analysis["scored_historical"]["score"] >= analysis["threshold"]
).mean()
predicted_future_rate = (scored["score"] >= analysis["threshold"]).mean()
st.subheader("Seuil du taux de base : comparaison indicative")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Population": "2025 — observé",
                "Effectif": len(historical),
                "Taux / part estimée": observed_rate,
            },
            {
                "Population": "2025 — score au seuil du train",
                "Effectif": len(historical),
                "Taux / part estimée": predicted_hist_rate,
            },
            {
                "Population": "2026-03 — score au seuil du train",
                "Effectif": sample_size,
                "Taux / part estimée": predicted_future_rate,
            },
        ]
    ),
    width="stretch",
    hide_index=True,
    column_config={
        "Taux / part estimée": st.column_config.NumberColumn(format="%.1f%%"),
    },
)

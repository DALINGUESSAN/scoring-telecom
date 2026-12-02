import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import roc_curve

from scoree_shared import require_analysis


analysis = require_analysis()
st.title("Comparer et valider les modèles")
st.write(
    "Cinq modèles sont comparés sur le même split stratifié 70/30. "
    "L’AUC résume la qualité de classement; les autres mesures utilisent "
    "le seuil égal au taux de résiliation du train."
)

metrics = analysis["model_metrics"]
best = metrics.iloc[0]
first, second, third = st.columns(3)
first.metric("Modèle retenu", str(best["Modèle"]))
second.metric("AUC test", f"{best['AUC test']:.3f}")
third.metric(
    "AUC validation croisée",
    f"{best['AUC CV moyenne']:.3f} ± {best['Écart-type CV']:.3f}",
)

st.subheader("AUC test et validation croisée")
chart_data = metrics.melt(
    id_vars="Modèle",
    value_vars=["AUC test", "AUC CV moyenne"],
    var_name="Évaluation",
    value_name="AUC",
)
chart = px.bar(
    chart_data,
    x="AUC",
    y="Modèle",
    color="Évaluation",
    barmode="group",
    orientation="h",
    error_x=chart_data["Modèle"].map(
        metrics.set_index("Modèle")["Écart-type CV"]
    ).where(chart_data["Évaluation"].eq("AUC CV moyenne"), 0),
    labels={"AUC": "Aire sous la courbe ROC"},
)
chart.update_layout(yaxis_title=None, xaxis_range=[0, 1], legend_title=None)
st.plotly_chart(chart, width="stretch")
st.dataframe(
    metrics,
    width="stretch",
    hide_index=True,
    column_config={
        "AUC test": st.column_config.NumberColumn(format="%.3f"),
        "AUC CV moyenne": st.column_config.NumberColumn(format="%.3f"),
        "Écart-type CV": st.column_config.NumberColumn(format="%.3f"),
    },
)

st.subheader("Robustesse : test exact de McNemar")
mcnemar = analysis["mcnemar"]
model_a, model_b = mcnemar["models"]
st.write(
    f"Comparaison des deux meilleurs modèles au seuil {analysis['threshold']:.3f} : "
    f"**{model_a}** et **{model_b}**."
)
st.dataframe(
    pd.DataFrame(
        [
            {
                "Comparaison": f"{model_a} correct / {model_b} incorrect",
                "Observations": mcnemar["first_only"],
            },
            {
                "Comparaison": f"{model_a} incorrect / {model_b} correct",
                "Observations": mcnemar["second_only"],
            },
        ]
    ),
    width="stretch",
    hide_index=True,
)
if mcnemar["pvalue"] < 0.05:
    st.warning(
        f"Différence détectée au seuil de 5 % (p = {mcnemar['pvalue']:.4g})."
    )
else:
    st.info(
        f"Pas de différence significative détectée (p = {mcnemar['pvalue']:.4g}); "
        "la stabilité et l’interprétabilité peuvent départager les modèles."
    )

st.subheader("Évaluation du modèle retenu")
metric_values = analysis["threshold_metrics"]
cards = st.columns(4)
for column, label, key in zip(
    cards,
    ("Accuracy", "Précision", "Rappel", "F1-score"),
    ("accuracy", "precision", "recall", "f1"),
):
    column.metric(label, f"{metric_values[key]:.3f}")
st.caption(
    f"Seuil appliqué : {analysis['threshold']:.3%}, égal au taux de "
    "résiliation observé dans l’échantillon d’apprentissage."
)

left, right = st.columns(2)
with left:
    confusion = analysis["confusion"].rename(
        index={0: "Actif", 1: "Résilié"},
        columns={0: "Prédit actif", 1: "Prédit résilié"},
    )
    st.plotly_chart(
        px.imshow(
            confusion,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Prédiction", "y": "Statut réel", "color": "Clients"},
            title="Matrice de confusion",
        ),
        width="stretch",
    )
with right:
    roc_rows = []
    for model_name, scores in analysis["test_scores"].items():
        false_positive, true_positive, _ = roc_curve(
            analysis["test_target"], scores
        )
        roc_rows.extend(
            {
                "Taux de faux positifs": x,
                "Taux de vrais positifs": y,
                "Modèle": model_name,
            }
            for x, y in zip(false_positive, true_positive)
        )
    roc_data = pd.DataFrame(roc_rows)
    roc_chart = px.line(
        roc_data,
        x="Taux de faux positifs",
        y="Taux de vrais positifs",
        color="Modèle",
        title="Courbes ROC sur le test",
    )
    roc_chart.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line={"dash": "dash", "color": "gray"},
    )
    st.plotly_chart(roc_chart, width="stretch")

st.subheader("Déciles et concentration des résiliations")
deciles = analysis["test_deciles"]
st.dataframe(
    deciles,
    width="stretch",
    hide_index=True,
    column_config={
        "taux_resiliation": st.column_config.NumberColumn(format="%.1f%%"),
        "lift": st.column_config.NumberColumn(format="%.2f"),
        "part_clients_cumulee": st.column_config.NumberColumn(format="%.1f%%"),
        "part_resiliations_cumulee": st.column_config.NumberColumn(format="%.1f%%"),
    },
)
concentration = pd.concat(
    [
        pd.DataFrame(
            [{"part_clients_cumulee": 0.0, "part_resiliations_cumulee": 0.0}]
        ),
        deciles[["part_clients_cumulee", "part_resiliations_cumulee"]],
    ],
    ignore_index=True,
)
concentration_chart = px.line(
    concentration,
    x="part_clients_cumulee",
    y="part_resiliations_cumulee",
    markers=True,
    labels={
        "part_clients_cumulee": "Part de clients ciblés",
        "part_resiliations_cumulee": "Part des résiliations captées",
    },
)
concentration_chart.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=1,
    y1=1,
    line={"dash": "dash", "color": "gray"},
)
concentration_chart.update_xaxes(tickformat=".0%")
concentration_chart.update_yaxes(tickformat=".0%")
st.plotly_chart(concentration_chart, width="stretch")
st.metric("Indice de Gini", f"{2 * best['AUC test'] - 1:.3f}")

with st.expander("Limites de la validation"):
    st.markdown(
        """
        - Le meilleur modèle est sélectionné sur l’AUC du test; cette sélection
          peut rendre cette estimation optimiste.
        - Le WOE et les imputations sont appris sur le train complet puis
          réutilisés pour la validation croisée, comme dans le notebook. Les
          plis CV ne réapprennent donc pas chaque transformation.
        - Les probabilités des modèles ne sont pas nécessairement calibrées.
          Accuracy, précision, rappel et F1 dépendent du seuil choisi.
        - Les associations statistiques et les scores ne démontrent pas de
          causalité ni une performance future garantie.
        """
    )

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.tree import DecisionTreeClassifier, export_text

from scoree_shared import require_analysis


analysis = require_analysis()
st.title("Interprétation et méthode")
st.write(
    f"Modèle retenu automatiquement selon l’AUC test : "
    f"**{analysis['best_model_name']}**. Les sorties ci-dessous décrivent "
    "les facteurs utilisés par le modèle, sans établir de causalité."
)

model = analysis["models"][analysis["best_model_name"]]
features = analysis["features"]
importance = getattr(model, "feature_importances_", None)
if importance is not None:
    importance_table = pd.DataFrame(
        {"Variable": features, "Importance": importance}
    ).sort_values("Importance", ascending=False)
    st.subheader("Importance des variables")
    st.plotly_chart(
        px.bar(
            importance_table.head(15).sort_values("Importance"),
            x="Importance",
            y="Variable",
            orientation="h",
            labels={"Importance": "Importance du modèle"},
        ),
        width="stretch",
    )
    st.dataframe(importance_table.head(15), width="stretch", hide_index=True)
else:
    st.info(
        f"{analysis['best_model_name']} ne fournit pas d’importance native "
        "des variables. Les coefficients logistiques et les règles de l’arbre "
        "simplifié sont présentés ci-dessous."
    )

st.subheader("Sens des effets : odds-ratios logistiques")
logistic = analysis["models"]["Régression logistique"]
odds_ratios = pd.DataFrame(
    {
        "Variable": features,
        "Coefficient standardisé": logistic.coef_[0],
        "Odds-ratio": np.exp(np.clip(logistic.coef_[0], -20, 20)),
    }
).sort_values("Odds-ratio", ascending=False)
left, right = st.columns(2)
with left:
    st.markdown("**Association positive avec le risque (odds-ratio > 1)**")
    st.dataframe(
        odds_ratios.loc[odds_ratios["Odds-ratio"] > 1].head(10),
        width="stretch",
        hide_index=True,
        column_config={
            "Coefficient standardisé": st.column_config.NumberColumn(format="%.3f"),
            "Odds-ratio": st.column_config.NumberColumn(format="%.3f"),
        },
    )
with right:
    st.markdown("**Association négative avec le risque (odds-ratio < 1)**")
    st.dataframe(
        odds_ratios.loc[odds_ratios["Odds-ratio"] < 1]
        .sort_values("Odds-ratio")
        .head(10),
        width="stretch",
        hide_index=True,
        column_config={
            "Coefficient standardisé": st.column_config.NumberColumn(format="%.3f"),
            "Odds-ratio": st.column_config.NumberColumn(format="%.3f"),
        },
    )
st.caption(
    "L’odds-ratio correspond ici à une variation d’un écart-type de la "
    "variable standardisée; il ne s’interprète pas comme un effet causal."
)

st.subheader("Arbre simplifié : règles lisibles")
tree = DecisionTreeClassifier(
    max_depth=3,
    min_samples_leaf=max(1, min(300, len(analysis["train_target"]) // 20)),
    random_state=42,
)
tree.fit(analysis["train_encoded"], analysis["train_target"])
st.code(
    export_text(tree, feature_names=list(analysis["train_encoded"].columns)),
    language="text",
)

st.subheader("Contrôles et limites")
first, second, third = st.columns(3)
first.metric(
    "`nb_options` ≠ somme des flags",
    f"{analysis['option_mismatch_rate']:.1%}",
)
second.metric(
    "`nb_options` ≥ somme des flags",
    f"{analysis['option_ge_flags_rate']:.1%}",
)
third.metric(
    "Valeurs manquantes après préparation train",
    str(analysis["missing_values"]["train_after_imputation"]),
)

st.markdown(
    """
    - Les doublons d’identifiant et les lignes dont la cible est manquante
      sont retirés; les codes postaux à trois caractères sont écartés.
    - Les variables âge, ancienneté, évolution d’usage et gamme de téléphone
      sont dérivées des colonnes du notebook.
    - Médianes, fréquences d’enseigne, bornes de winsorisation et WOE sont
      appris à partir du train uniquement puis appliqués au test et à 2026.
    - Les départements rares (moins de 50 clients dans le train) sont regroupés
      sous « Autre ».
    - La validation croisée réutilise le WOE et les imputations appris sur le
      train complet; les plis ne réapprennent pas ces transformations.
    - Le meilleur modèle est choisi sur un seul AUC test; son score peut donc
      être optimiste. L’analyse doit être répétée au fil des nouvelles bases.
    - Le gain de campagne repose sur des hypothèses de coût, de valeur client
      et d’efficacité qui doivent être remplacées par des chiffres métier.
    """
)

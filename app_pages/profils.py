import pandas as pd
import plotly.express as px
import streamlit as st

from scoree_core import (
    TARGET,
    categorical_associations,
    categorical_profile,
    quantitative_associations,
)
from scoree_shared import require_analysis


analysis = require_analysis()
train = analysis["train_eda"]
target = analysis["train_target"]
st.title("Profils et qualité des variables")
st.write(
    "L’exploration porte uniquement sur l’échantillon d’apprentissage, "
    "comme dans le notebook, afin de préserver le test final."
)

categorical_tab, quantitative_tab, correlation_tab = st.tabs(
    ["Variables qualitatives", "Variables quantitatives", "Corrélations"]
)
with categorical_tab:
    associations = categorical_associations(train, target)
    if associations.empty:
        st.info("Aucune variable qualitative exploitable dans cet échantillon.")
    else:
        st.subheader("Force d’association avec la résiliation")
        st.dataframe(
            associations,
            width="stretch",
            hide_index=True,
            column_config={
                "v_cramer": st.column_config.NumberColumn(format="%.3f"),
                "t_tschuprow": st.column_config.NumberColumn(format="%.3f"),
                "information_value": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        chart = px.bar(
            associations.sort_values("information_value"),
            x="information_value",
            y="variable",
            orientation="h",
            color="information_value",
            color_continuous_scale="Blues",
            labels={
                "information_value": "Information Value",
                "variable": "Variable",
            },
        )
        chart.update_layout(coloraxis_showscale=False, yaxis_title=None)
        st.plotly_chart(chart, width="stretch")
        st.caption(
            "Repères usuels d’IV : < 0,02 faible pouvoir prédictif; "
            "0,02–0,10 faible; 0,10–0,30 moyen; > 0,30 fort. "
            "Ces mesures ne démontrent pas de causalité."
        )

        available = [
            column
            for column in (
                "csp",
                "segment_valeur",
                "enseigne",
                "duree_offre_initiale",
                "duree_offre_actuelle",
            )
            if column in train
        ]
        variable = st.selectbox("Profil détaillé", available)
        profile = categorical_profile(train, variable, target)
        st.dataframe(
            profile,
            width="stretch",
            hide_index=True,
            column_config={
                "taux_resiliation": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        chart = px.bar(
            profile.sort_values("taux_resiliation"),
            x="taux_resiliation",
            y="modalite",
            orientation="h",
            color="taux_resiliation",
            labels={
                "taux_resiliation": "Taux de résiliation",
                "modalite": "Modalité",
            },
        )
        chart.add_vline(
            x=float(target.mean()),
            line_dash="dash",
            annotation_text="Taux global train",
        )
        chart.update_layout(xaxis_tickformat=".1%", coloraxis_showscale=False)
        st.plotly_chart(chart, width="stretch")

with quantitative_tab:
    quantitative = quantitative_associations(train, target)
    if quantitative.empty:
        st.info("Aucune variable quantitative exploitable.")
    else:
        st.subheader("Comparaison des distributions selon le statut")
        st.dataframe(
            quantitative,
            width="stretch",
            hide_index=True,
            column_config={
                "ks": st.column_config.NumberColumn(format="%.3f"),
                "eta2": st.column_config.NumberColumn(format="%.3f"),
                "cohens_d": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        variable = st.selectbox(
            "Distribution à explorer",
            quantitative["variable"].tolist(),
            key="quantitative_profile",
        )
        plot_data = train[[variable, TARGET]].copy()
        plot_data["Statut"] = plot_data[TARGET].map(
            {0: "Actifs", 1: "Résiliés"}
        )
        first, second = st.columns(2)
        with first:
            box = px.box(
                plot_data,
                x="Statut",
                y=variable,
                color="Statut",
                color_discrete_map={
                    "Actifs": "#31688e",
                    "Résiliés": "#d1495b",
                },
                points=False,
            )
            st.plotly_chart(box, width="stretch")
        with second:
            histogram = px.histogram(
                plot_data,
                x=variable,
                color="Statut",
                histnorm="probability density",
                barmode="overlay",
                opacity=0.55,
                color_discrete_map={
                    "Actifs": "#31688e",
                    "Résiliés": "#d1495b",
                },
            )
            st.plotly_chart(histogram, width="stretch")
        st.caption(
            "KS mesure l’écart maximal entre distributions; η² et Cohen d "
            "résument une taille d’effet. Une p-valeur faible ne signifie pas "
            "nécessairement un effet important."
        )

with correlation_tab:
    numeric_columns = [
        column
        for column in analysis["train_features"].select_dtypes(
            include="number"
        ).columns
        if column in train
    ]
    numeric_columns.append(TARGET)
    correlations = train[numeric_columns].corr(method="spearman")
    st.subheader("Corrélations de Spearman")
    st.plotly_chart(
        px.imshow(
            correlations,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            text_auto=".2f",
            labels={"color": "Corrélation"},
        ),
        width="stretch",
    )
    st.dataframe(correlations, width="stretch")

import pandas as pd
import plotly.express as px
import streamlit as st

from app_shared import get_project_data
from scoring_core import categorical_profile, numeric_profile


context = get_project_data()
historical = context["historical_features"]

st.title("Analyse du profil des clients")
st.write(
    "Les comparaisons portent uniquement sur la base historique. Elles montrent "
    "comment les profils observés diffèrent entre clients actifs et résiliés."
)

qualitative = []
quantitative = []
for column in historical.columns:
    if column in {"id_client", "code_postal", "flag_resiliation"}:
        continue
    series = historical[column]
    if column.startswith("date_"):
        continue
    if column.startswith("flag_") or not pd.api.types.is_numeric_dtype(series):
        qualitative.append(column)
    elif series.nunique(dropna=True) <= 12:
        qualitative.append(column)
        quantitative.append(column)
    else:
        quantitative.append(column)

first, second = st.columns(2)
with first:
    analysis_type = st.segmented_control(
        "Type de variable",
        options=["Qualitative", "Quantitative"],
        default="Qualitative",
        key="profile_type",
    )
with second:
    available = qualitative if analysis_type == "Qualitative" else quantitative
    default_variable = (
        "segment_valeur"
        if analysis_type == "Qualitative" and "segment_valeur" in available
        else ("vol_appels_m1" if "vol_appels_m1" in available else available[0])
    )
    variable = st.selectbox(
        "Variable à étudier",
        options=available,
        index=available.index(default_variable),
    )

if analysis_type == "Qualitative":
    table, measures = categorical_profile(historical, variable)
    st.subheader(f"Résiliation selon {variable}")
    chart_data = table.reset_index()
    stacked_data = chart_data.melt(
        id_vars=[variable],
        value_vars=["résiliés", "actifs"],
        var_name="Statut",
        value_name="Clients",
    )
    stacked_data["Statut"] = stacked_data["Statut"].map(
        {"résiliés": "Résiliés", "actifs": "Actifs"}
    )
    stacked_data["Statut"] = pd.Categorical(
        stacked_data["Statut"], categories=["Actifs", "Résiliés"], ordered=True
    )
    rates_tab, distribution_tab, composition_tab = st.tabs(
        ["Taux de résiliation", "Effectifs clients", "Poids des modalités"]
    )
    with rates_tab:
        rate_data = chart_data.sort_values("taux_résiliation")
        chart = px.bar(
            rate_data,
            x="taux_résiliation",
            y=variable,
            orientation="h",
            text=rate_data["taux_résiliation"].map(lambda value: f"{value:.1%}"),
            labels={"taux_résiliation": "Taux de résiliation", variable: variable},
            color="taux_résiliation",
            color_continuous_scale="Blues",
        )
        chart.add_vline(
            x=context["summary"].churn_rate,
            line_dash="dash",
            line_color="#d1495b",
            annotation_text="Taux global",
        )
        chart.update_layout(
            coloraxis_showscale=False,
            xaxis_tickformat=".0%",
            yaxis_title=None,
            xaxis_title="Résiliés dans la modalité",
        )
        st.plotly_chart(chart, width="stretch")
    with distribution_tab:
        chart = px.bar(
            stacked_data,
            x=variable,
            y="Clients",
            color="Statut",
            barmode="stack",
            color_discrete_map={"Actifs": "#31688e", "Résiliés": "#d1495b"},
            labels={"Clients": "Nombre de clients"},
        )
        chart.update_layout(xaxis_title=variable, yaxis_title="Nombre de clients")
        st.plotly_chart(chart, width="stretch")
    with composition_tab:
        composition = chart_data.melt(
            id_vars=[variable],
            value_vars=["part_base", "part_des_résiliés"],
            var_name="Population",
            value_name="Part",
        )
        composition["Population"] = composition["Population"].map(
            {
                "part_base": "Dans toute la base",
                "part_des_résiliés": "Parmi les résiliés",
            }
        )
        chart = px.bar(
            composition,
            x=variable,
            y="Part",
            color="Population",
            barmode="group",
            text=composition["Part"].map(lambda value: f"{value:.1%}"),
            color_discrete_map={
                "Dans toute la base": "#31688e",
                "Parmi les résiliés": "#d1495b",
            },
            labels={"Part": "Part de la population"},
        )
        chart.update_layout(yaxis_tickformat=".0%", yaxis_title="Part de la population")
        st.plotly_chart(chart, width="stretch")
    st.subheader("Tableau détaillé et mesures d'association")
    st.dataframe(
        table.style.format(
            {
                "part_base": "{:.1%}",
                "part_des_résiliés": "{:.1%}",
                "taux_résiliation": "{:.1%}",
                "cohen_h": "{:.3f}",
                "woe_risque": "{:.3f}",
                "contribution_iv": "{:.4f}",
                "valeur_test": "{:.2f}",
            }
        ),
        width="stretch",
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("V de Cramer", f"{measures['cramers_v']:.3f}")
    metric_columns[1].metric("T de Tschuprow", f"{measures['tschuprow_t']:.3f}")
    metric_columns[2].metric("Information Value", f"{measures['information_value']:.3f}")
    metric_columns[3].metric("p-valeur du khi-deux", f"{measures['p_value']:.3g}")
    st.caption(
        "La valeur test et Cohen h situent chaque modalité par rapport au taux "
        "global. Un WOE positif signale une modalité surreprésentée parmi les "
        "résiliés. L'IV et le khi-deux décrivent une association, pas une causalité."
    )
else:
    table, measures = numeric_profile(historical, variable)
    st.subheader(f"Distribution de {variable} par statut")
    st.dataframe(
        table.style.format(
            {
                "moyenne": "{:,.2f}",
                "écart_type": "{:,.2f}",
                "minimum": "{:,.2f}",
                "Q1": "{:,.2f}",
                "médiane": "{:,.2f}",
                "Q3": "{:,.2f}",
                "maximum": "{:,.2f}",
                "IC95_inf": "{:,.2f}",
                "IC95_sup": "{:,.2f}",
            }
        ),
        width="stretch",
    )
    plot_data = historical[[variable, "flag_resiliation"]].copy()
    plot_data[variable] = pd.to_numeric(plot_data[variable], errors="coerce")
    plot_data["Statut"] = plot_data["flag_resiliation"].map(
        {"0": "Actifs", "1": "Résiliés", 0: "Actifs", 1: "Résiliés"}
    )
    plot_data = plot_data.dropna(subset=[variable, "Statut"])
    distribution_tab, ecdf_tab, mean_tab = st.tabs(
        ["Boîte et densité", "Courbes cumulées", "Moyennes et IC à 95 %"]
    )
    with distribution_tab:
        box_column, density_column = st.columns(2)
        with box_column:
            box_chart = px.box(
                plot_data,
                x="Statut",
                y=variable,
                color="Statut",
                color_discrete_map={"Actifs": "#31688e", "Résiliés": "#d1495b"},
                points=False,
            )
            box_chart.update_layout(
                showlegend=False,
                xaxis_title=None,
                yaxis_title=variable,
                title="Boîtes à moustaches",
            )
            st.plotly_chart(box_chart, width="stretch")
        with density_column:
            density_chart = px.histogram(
                plot_data,
                x=variable,
                color="Statut",
                histnorm="probability density",
                barmode="overlay",
                opacity=0.55,
                nbins=40,
                color_discrete_map={"Actifs": "#31688e", "Résiliés": "#d1495b"},
                labels={variable: variable, "density": "Densité"},
                title="Histogrammes de densité",
            )
            density_chart.update_layout(yaxis_title="Densité", legend_title=None)
            st.plotly_chart(density_chart, width="stretch")
    with ecdf_tab:
        ecdf_chart = px.ecdf(
            plot_data,
            x=variable,
            color="Statut",
            ecdfnorm="probability",
            color_discrete_map={"Actifs": "#31688e", "Résiliés": "#d1495b"},
            labels={variable: variable, "ecdf": "Proportion cumulée"},
            title="Proportion de clients ayant une valeur inférieure ou égale à x",
        )
        ecdf_chart.update_layout(
            xaxis_title=variable,
            yaxis_title="Proportion cumulée",
            yaxis_tickformat=".0%",
            legend_title=None,
        )
        st.plotly_chart(ecdf_chart, width="stretch")
    with mean_tab:
        mean_data = table.reset_index().rename(
            columns={"flag_resiliation": "Statut"}
        )
        mean_chart = px.scatter(
            mean_data,
            x="moyenne",
            y="Statut",
            color="Statut",
            color_discrete_map={
                "Actifs (0)": "#31688e",
                "Résiliés (1)": "#d1495b",
            },
            labels={"moyenne": "Moyenne avec IC à 95 %"},
            title="Comparaison des moyennes",
        )
        mean_chart.update_traces(
            error_x={
                "type": "data",
                "symmetric": False,
                "array": mean_data["IC95_sup"] - mean_data["moyenne"],
                "arrayminus": mean_data["moyenne"] - mean_data["IC95_inf"],
            }
        )
        mean_chart.update_layout(
            showlegend=False,
            xaxis_title=f"Moyenne de {variable}",
            yaxis_title=None,
        )
        st.plotly_chart(mean_chart, width="stretch")
    st.subheader("Résumé statistique")
    test_columns = st.columns(4)
    test_columns[0].metric("KS (distance)", f"{measures['ks_d']:.3f}")
    test_columns[1].metric("Eta carré", f"{measures['eta_squared']:.3f}")
    test_columns[2].metric(
        "Cohen d (résiliés − actifs)", f"{measures['cohens_d']:.3f}"
    )
    test_columns[3].metric("p-valeur de Welch", f"{measures['welch_p']:.3g}")
    with st.expander("Autres tests statistiques"):
        st.write(
            {
                "Welch, p-valeur": measures["welch_p"],
                "Mann–Whitney, p-valeur": measures["mann_whitney_p"],
                "Kolmogorov–Smirnov, p-valeur": measures["ks_p"],
            }
        )
    st.caption(
        "Les intervalles à 95 % portent sur les moyennes. Les tests comparent "
        "des distributions ; une p-valeur faible ne mesure pas l'importance "
        "pratique de l'écart."
    )

import pandas as pd
import streamlit as st

from scoree_core import DataValidationError
from scoree_shared import get_input_bytes, load_source_bases, run_notebook_analysis


st.title("Scoree · scoring de résiliation Telecom")
st.markdown(
    "Application interactive du notebook **Scoree_final.ipynb** : qualité des "
    "données, profils de résiliation, comparaison de modèles, interprétation "
    "et pilotage d’une campagne 2026."
)

historical_bytes, application_bytes = get_input_bytes()
if historical_bytes is None or application_bytes is None:
    st.info(
        "Téléversez les deux fichiers séparés par des points-virgules dans la "
        "barre latérale : l’historique 2025 avec `flag_resiliation`, puis la "
        "base 2026 sans cette cible."
    )
    st.stop()

try:
    historical, application = load_source_bases(
        historical_bytes, application_bytes
    )
except DataValidationError as exc:
    st.error(f"Les bases ne respectent pas le format attendu : {exc}")
    st.stop()

target = pd.to_numeric(historical["flag_resiliation"], errors="coerce")
first, second, third, fourth = st.columns(4)
first.metric("Clients historiques", f"{len(historical):,}".replace(",", " "))
second.metric(
    "Résiliations observées",
    f"{int(target.eq(1).sum()):,}".replace(",", " "),
)
third.metric("Taux observé", f"{target.mean():.1%}")
fourth.metric("Clients à scorer", f"{len(application):,}".replace(",", " "))

with st.expander("Aperçu et qualité des fichiers", expanded=True):
    history_tab, application_tab = st.tabs(["Historique 2025", "Base 2026"])
    with history_tab:
        st.caption(
            f"{historical.shape[0]:,} lignes · {historical.shape[1]} colonnes"
            .replace(",", " ")
        )
        st.dataframe(
            historical.drop(columns=["id_client"], errors="ignore").head(8),
            width="stretch",
            hide_index=True,
        )
        missing = historical.isna().sum()
        missing_table = pd.DataFrame(
            {
                "Variable": missing.index,
                "Valeurs manquantes": missing.values,
                "Part manquante": (missing / len(historical)).values,
            }
        ).query("`Valeurs manquantes` > 0")
        if not missing_table.empty:
            st.dataframe(
                missing_table.sort_values("Valeurs manquantes", ascending=False),
                width="stretch",
                hide_index=True,
                column_config={"Part manquante": st.column_config.NumberColumn(format="%.1f%%")},
            )
        else:
            st.success("Aucune valeur manquante dans les colonnes chargées.")
    with application_tab:
        st.caption(
            f"{application.shape[0]:,} lignes · {application.shape[1]} colonnes"
            .replace(",", " ")
        )
        st.dataframe(
            application.drop(columns=["id_client"], errors="ignore").head(8),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Valeurs manquantes : {int(application.isna().sum().sum()):,}"
            .replace(",", " ")
        )

with st.expander("Méthode de préparation du notebook"):
    st.markdown(
        """
        - Retrait des doublons d’identifiant, traitement des dates et du code
          postal, puis création des variables d’ancienneté, d’âge et
          d’évolution des usages.
        - Séparation stratifiée 70/30 avant apprentissage des médianes,
          fréquences, bornes de winsorisation et encodages WOE.
        - Comparaison de cinq classifieurs, AUC de test et validation croisée
          stratifiée à cinq plis; le meilleur AUC test pilote le scoring.
        - Le seuil de décision et la taille de campagne sont des choix métier,
          distincts de la qualité de classement du modèle.
        """
    )

if st.button(
    "Lancer l’analyse complète",
    type="primary",
    icon=":material/model_training:",
    disabled=target.dropna().nunique() != 2,
):
    try:
        with st.spinner(
            "Nettoyage, validation croisée des modèles et scoring de 2026…"
        ):
            analysis = run_notebook_analysis(
                historical_bytes, application_bytes
            )
        st.session_state["scoree_analysis"] = analysis
        st.session_state["scoree_analysis_fingerprint"] = st.session_state.get(
            "input_fingerprint"
        )
        st.success(
            f"Analyse terminée. Modèle retenu : **{analysis['best_model_name']}** "
            f"(AUC test {analysis['model_metrics'].iloc[0]['AUC test']:.3f})."
        )
    except DataValidationError as exc:
        st.error(f"Impossible d’exécuter l’analyse : {exc}")

analysis = st.session_state.get("scoree_analysis")
if analysis is not None and st.session_state.get(
    "scoree_analysis_fingerprint"
) == st.session_state.get("input_fingerprint"):
    st.subheader("Résultats clés")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Modèle retenu", analysis["best_model_name"])
    metric_columns[1].metric(
        "AUC sur le test",
        f"{analysis['model_metrics'].iloc[0]['AUC test']:.3f}",
    )
    metric_columns[2].metric("PSI 2025 → 2026", f"{analysis['psi']:.3f}")
    metric_columns[3].metric(
        "Variables explicatives", str(len(analysis["features"]))
    )
    st.dataframe(
        analysis["model_metrics"],
        width="stretch",
        hide_index=True,
        column_config={
            "AUC test": st.column_config.NumberColumn(format="%.3f"),
            "AUC CV moyenne": st.column_config.NumberColumn(format="%.3f"),
            "Écart-type CV": st.column_config.NumberColumn(format="%.3f"),
        },
    )

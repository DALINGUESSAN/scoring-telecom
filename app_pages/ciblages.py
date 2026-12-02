import streamlit as st

from app_shared import (
    evaluate_model,
    get_project_data,
    run_univariate_comparison,
)
from scoring_core import (
    APPLICATION_DATE,
    RANDOM_STATE,
    build_c1,
    build_c2,
    build_c3,
    export_ids,
    fit_final_c4,
)


context = get_project_data()
application = context["application"]
st.title("Construire et exporter une cible")
st.write(
    "Chaque approche produit exactement 2 000 identifiants uniques de la base "
    "2026. Téléchargez le fichier texte sans en-tête pour utiliser la liste."
)

random_list = build_c1(application)
eligible_list, eligible_count = build_c2(application)
_, univariate_summary = run_univariate_comparison(context)
profile_list, selected_rule, profile_rates = build_c3(
    context["historical_features"],
    context["application_features"],
    application,
    context["target"],
    univariate_summary,
    context["candidates"],
)
selected_classes = context["application_features"].loc[
    context["application_features"]["id_client"].isin(profile_list["id_client"]),
    "classe_echeance",
]
expiry_share = selected_classes.value_counts(dropna=False)

st.subheader("C1 · Ciblage aléatoire")
with st.container(border=True):
    st.write(
        f"Tirage aléatoire reproductible de {len(random_list):,} clients "
        f"parmi {len(application):,}.".replace(",", " ")
    )
    st.download_button(
        "Télécharger C1_Nguessan.txt",
        data=export_ids(random_list, "C1_Nguessan.txt"),
        file_name="C1_Nguessan.txt",
        mime="text/plain",
        icon=":material/download:",
        key="download_c1",
    )

st.subheader("C2 · Règle métier d’échéance")
with st.container(border=True):
    st.write(
        f"La règle retient {eligible_count:,} clients dont l'engagement est déjà "
        f"terminé ou se termine dans les 120 jours suivant le "
        f"{APPLICATION_DATE:%d/%m/%Y} ; les {len(eligible_list):,} dates les plus "
        "proches sont exportées.".replace(",", " ")
    )
    st.download_button(
        "Télécharger C2_Nguessan.txt",
        data=export_ids(eligible_list, "C2_Nguessan.txt"),
        file_name="C2_Nguessan.txt",
        mime="text/plain",
        icon=":material/download:",
        key="download_c2",
    )

st.subheader("C3 · Profil statistique univarié")
with st.container(border=True):
    st.write(
        f"Meilleur critère simple en validation croisée : "
        f"**{selected_rule}**. Chaque critère est testé séparément, "
        "conformément au TD."
    )
    st.dataframe(
        profile_rates.head(10).reset_index().rename(
            columns={"profile": "Modalité", "score_lissé": "Taux lissé"}
        ).style.format({"Taux lissé": "{:.1%}"}),
        width="stretch",
        hide_index=True,
    )
    if len(expiry_share) == 1:
        expiry_class = str(expiry_share.index[0])
        selected_expiry = context["application_features"].loc[
            context["application_features"]["id_client"].isin(profile_list["id_client"]),
            "jours_avant_fin_engagement",
        ]
        st.info(
            f"Dans ce ciblage, les 2 000 clients appartiennent à la même classe "
            f"de quantiles d’échéance ({expiry_class}). Leurs fins d’engagement "
            f"vont de {selected_expiry.min():.0f} à {selected_expiry.max():.0f} "
            "jours par rapport au 31/03/2026 : il ne s’agit pas d’une date "
            "d’échéance unique."
        )
    else:
        st.info(
            "Les clients C3 appartiennent à plusieurs classes d’échéance : "
            f"{expiry_share.to_dict()}."
        )
    st.download_button(
        "Télécharger C3_Nguessan.txt",
        data=export_ids(profile_list, "C3_Nguessan.txt"),
        file_name="C3_Nguessan.txt",
        mime="text/plain",
        icon=":material/download:",
        key="download_c3",
    )

st.subheader("C4 · Modèle supervisé exploratoire")
st.warning(
    "C4 est un complément facultatif ; il ne remplace pas le ciblage profilé "
    "C3 demandé par le TD."
)
if "c4_metrics" not in st.session_state:
    if st.button(
        "Évaluer puis produire C4",
        type="primary",
        icon=":material/model_training:",
        key="run_c4",
    ):
        with st.status("Entraînement et validation du modèle…", expanded=True) as status:
            metrics = evaluate_model(context["historical"])
            st.session_state["c4_metrics"] = metrics
            result, _, _ = fit_final_c4(context["historical"], application)
            st.session_state["c4_export_bytes"] = export_ids(
                result, "C4_Nguessan.txt"
            )
            status.update(label="C4 est prêt.", state="complete", expanded=False)

if "c4_metrics" in st.session_state:
    metrics = st.session_state["c4_metrics"]
    st.metric(
        "Résiliés dans les 2 000 premiers en validation",
        f"{metrics['top_target_churned']:.0f}",
        help="Mesure sur un quart de la base historique tenu à l'écart.",
    )
    with st.expander("Méthode du pipeline C4"):
        st.markdown(
            """
            - Les données sont séparées en 75 % d'apprentissage et 25 % de
              validation avant l'entraînement.
            - La médiane, les catégories manquantes et le codage sont appris
              **uniquement dans le pipeline** sur les données d'apprentissage.
            - Les paramètres du modèle sont ajustés sur ces données, puis les
              2 000 meilleures probabilités sont comptées sur le jeu tenu à
              l'écart.
            - Pour une application 2026, le pipeline final est réentraîné sur
              toute la base historique 2025, puis appliqué aux clients 2026.
            """
        )
    st.download_button(
        "Télécharger C4_Nguessan.txt",
        data=st.session_state["c4_export_bytes"],
        file_name="C4_Nguessan.txt",
        mime="text/plain",
        icon=":material/download:",
        key="download_c4",
    )

with st.expander("Contrôles du format d’export"):
    st.markdown(
        """
        - Fichier texte avec **une seule colonne**, sans en-tête.
        - Exactement **2 000 lignes**, sans doublons, guillemets ni numéros de ligne.
        - Les identifiants viennent de la base 2026.
        - Les fins de ligne sont au format Windows (CRLF).
        """
    )

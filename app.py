"""Entrypoint for the French telecom-scoring dashboard."""

from __future__ import annotations

import streamlit as st

from scoree_shared import fingerprint_inputs

st.set_page_config(
    page_title="Scoree | Résiliation Telecom",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.title("Scoree · Telecom")
    st.caption("Scoring de résiliation · Scoree_final")
    st.divider()
    st.markdown("**Bases d’analyse**")
    historical_upload = st.file_uploader(
        "Base historique 2025-12",
        type=["txt", "csv"],
        key="historical_upload",
        help="Base avec flag_resiliation, séparée par des points-virgules.",
    )
    application_upload = st.file_uploader(
        "Base à scorer 2026-03",
        type=["txt", "csv"],
        key="application_upload",
        help="Même structure explicative, sans flag_resiliation.",
    )
    historical_bytes = historical_upload.getvalue() if historical_upload else None
    application_bytes = application_upload.getvalue() if application_upload else None
    st.session_state["historical_upload_bytes"] = historical_bytes
    st.session_state["application_upload_bytes"] = application_bytes

    input_fingerprint = fingerprint_inputs(historical_bytes, application_bytes)
    if st.session_state.get("input_fingerprint") != input_fingerprint:
        st.session_state.pop("scoree_analysis", None)
        st.session_state.pop("scoree_analysis_fingerprint", None)
        st.session_state["input_fingerprint"] = input_fingerprint

    st.divider()
    st.caption(
        "Les fichiers intégrés au dépôt sont publics. Un fichier téléversé "
        "remplace la base par défaut pour ta session."
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/accueil.py",
            title="Tableau de bord",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "app_pages/profils.py",
            title="Profils & qualité",
            icon=":material/analytics:",
        ),
        st.Page(
            "app_pages/comparaison.py",
            title="Comparer les modèles",
            icon=":material/compare_arrows:",
        ),
        st.Page(
            "app_pages/ciblages.py",
            title="Scoring & décision",
            icon=":material/target:",
        ),
        st.Page(
            "app_pages/rapport.py",
            title="Interprétation",
            icon=":material/description:",
        ),
    ]
)
page.run()

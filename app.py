"""Entrypoint for the French telecom-scoring dashboard."""

from __future__ import annotations

import hashlib

import streamlit as st


st.set_page_config(
    page_title="Scoring télécom | Profil client",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.title("Scoring télécom")
    st.caption("Projet de ciblage client · 2026")
    st.divider()
    st.markdown("**Bases facultatives**")
    historical_upload = st.file_uploader(
        "Remplacer la base historique 2025",
        type=["txt", "csv"],
        key="historical_upload",
        help="Fichier séparé par des points-virgules ; la base locale est utilisée par défaut.",
    )
    application_upload = st.file_uploader(
        "Remplacer la base de ciblage 2026",
        type=["txt", "csv"],
        key="application_upload",
        help="Les identifiants exportés proviennent toujours de cette base.",
    )
    historical_bytes = historical_upload.getvalue() if historical_upload else None
    application_bytes = application_upload.getvalue() if application_upload else None
    st.session_state["historical_upload_bytes"] = historical_bytes
    st.session_state["application_upload_bytes"] = application_bytes

    input_fingerprint = hashlib.sha256(
        (historical_bytes or b"base-historique-locale")
        + b"\0"
        + (application_bytes or b"base-ciblage-locale")
    ).hexdigest()
    if st.session_state.get("input_fingerprint") != input_fingerprint:
        st.session_state.pop("c4_export_bytes", None)
        st.session_state.pop("c4_metrics", None)
        st.session_state.pop("comparison_c4_metrics", None)
        st.session_state["input_fingerprint"] = input_fingerprint

    st.divider()
    st.caption(
        "Les fichiers téléversés sont traités par le serveur de l’application."
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/accueil.py",
            title="Vue d’ensemble",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "app_pages/profils.py",
            title="Analyse des profils",
            icon=":material/analytics:",
        ),
        st.Page(
            "app_pages/comparaison.py",
            title="Comparer les règles",
            icon=":material/compare_arrows:",
        ),
        st.Page(
            "app_pages/ciblages.py",
            title="Construire les ciblages",
            icon=":material/group_add:",
        ),
        st.Page(
            "app_pages/rapport.py",
            title="Rapport de projet",
            icon=":material/description:",
        ),
    ]
)
page.run()

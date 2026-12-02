from pathlib import Path

import streamlit as st

from app_shared import PROJECT_ROOT
from scoring_core import summarize_bases
from app_shared import get_project_data


context = get_project_data()
summary = summarize_bases(context["historical"], context["application"])
st.title("Rapport du projet")
st.write(
    "Le rapport détaille la problématique, les données, les analyses "
    "statistiques, les quatre stratégies de ciblage et leurs limites."
)

report_tex = PROJECT_ROOT / "Rapport_Scoring_Telecom_Nguessan.tex"
report_pdf = PROJECT_ROOT / "Rapport_Scoring_Telecom_Nguessan.pdf"
if report_pdf.is_file():
    st.success(f"PDF prêt · {report_pdf.stat().st_size / 1024:.0f} Ko")
    st.download_button(
        "Télécharger le rapport PDF",
        data=report_pdf.read_bytes(),
        file_name=report_pdf.name,
        mime="application/pdf",
        icon=":material/picture_as_pdf:",
    )
else:
    st.error(
        "Le PDF compilé n'est pas encore présent. Consultez le README pour le générer."
    )

if report_tex.is_file():
    st.download_button(
        "Télécharger la source LaTeX",
        data=report_tex.read_bytes(),
        file_name=report_tex.name,
        mime="text/plain",
        icon=":material/code:",
    )

st.subheader("Chiffres clés des données chargées")
first, second, third = st.columns(3)
first.metric("Clients 2025", f"{summary.historical_rows:,}".replace(",", " "))
second.metric("Résiliés 2025", f"{summary.churned:,}".replace(",", " "))
third.metric("Taux historique", f"{summary.churn_rate:.1%}")
st.caption(
    "Le rapport fourni documente les bases du projet présentes dans le dossier. "
    "Si vous chargez d'autres fichiers dans la barre latérale, les statistiques "
    "de cette page sont mises à jour, mais le PDF devra être recompilé pour les refléter."
)

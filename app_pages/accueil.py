import streamlit as st

from app_shared import get_project_data


context = get_project_data()
summary = context["summary"]

st.title("Du profil client au ciblage")
st.markdown(
    "Ce tableau de bord explique les données, décrit les résiliations passées "
    "et compare plusieurs façons de choisir **2 000 clients** à contacter."
)

first, second, third, fourth = st.columns(4)
first.metric("Clients historiques", f"{summary.historical_rows:,}".replace(",", " "))
second.metric("Résiliés observés", f"{summary.churned:,}".replace(",", " "))
third.metric("Taux historique", f"{summary.churn_rate:.1%}")
fourth.metric("Clients à cibler", f"{2_000:,}".replace(",", " "))

st.subheader("Le parcours des données")
left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("### Historique · 31 décembre 2025")
    st.write(
        f"{summary.historical_rows:,} clients et leur statut de résiliation "
        "observé entre janvier et mars 2026.".replace(",", " ")
    )
    st.caption(
        "Cette base sert à décrire les profils et à évaluer les règles sur des "
        "observations historiques."
    )
with right, st.container(border=True):
    st.markdown("### Application · 31 mars 2026")
    st.write(
        f"{summary.application_rows:,} clients dont les identifiants peuvent "
        "être sélectionnés.".replace(",", " ")
    )
    st.caption(
        "Cette base ne contient pas la cible. Aucun résultat de résiliation "
        "future n'est supposé connu."
    )

st.subheader("Quatre approches, une même taille de cible")
approaches = [
    ("C1 · Aléatoire", "Tire 2 000 clients au hasard : point de comparaison."),
    ("C2 · Métier", "Priorise les fins d’engagement déjà échues ou proches."),
    ("C3 · Profilé", "Compare des critères simples, un par un, sur 2025."),
    ("C4 · Modèle", "Ajoute un modèle supervisé exploratoire pour comparaison."),
]
for label, description in approaches:
    st.markdown(f"- **{label}** — {description}")

with st.container(border=True):
    st.markdown("### Comment lire les résultats")
    st.write(
        "Le nombre de résiliés retrouvé sur une validation historique est une "
        "estimation, pas une promesse pour la campagne suivante. Les analyses "
        "décrivent des associations ; elles ne démontrent pas de causalité."
    )
    st.caption(
        "Le C3 demandé par le TD reste fondé sur un seul critère à la fois. "
        "Les combinaisons multivariées et le modèle C4 sont présentés séparément "
        "comme compléments exploratoires."
    )

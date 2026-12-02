import plotly.express as px
import streamlit as st

from app_shared import (
    evaluate_business_rule,
    evaluate_model,
    format_rule_summary,
    get_project_data,
    run_full_comparison,
)


context = get_project_data()
st.title("Comparer les règles de ciblage")
st.write(
    "Chaque règle classe les clients d’un pli historique à partir des autres "
    "plis, puis compte les résiliés dans les 2 000 scores les plus élevés. "
    "Cette validation croisée limite l’évaluation sur les mêmes données "
    "que celles qui définissent les taux par profil."
)

folds, univariate_summary, results = run_full_comparison(context)
summary = (
    results.groupby(["type", "règle", "nombre_variables"], as_index=False)
    .agg(
        moyenne_resilies=("résiliés_dans_2000", "mean"),
        ecart_type=("résiliés_dans_2000", "std"),
        minimum=("résiliés_dans_2000", "min"),
        maximum=("résiliés_dans_2000", "max"),
        taux_moyen=("taux_dans_cible", "mean"),
    )
    .sort_values("moyenne_resilies", ascending=False)
)
random_reference = (
    context["summary"].churn_rate * 2_000
)

univariate_best = univariate_summary.iloc[0]
multivariate = summary.loc[summary["type"].eq("Multivarié")]
multivariate_best = multivariate.iloc[0]
first, second, third = st.columns(3)
first.metric(
    "Référence aléatoire",
    f"{random_reference:.0f} résiliés estimés",
    help="Calcul indicatif : taux historique global × 2 000.",
)
second.metric(
    "Meilleur critère simple",
    f"{univariate_best['moyenne_resilies']:.0f} / 2 000",
    str(univariate_best["règle"]),
)
third.metric(
    "Meilleure combinaison",
    f"{multivariate_best['moyenne_resilies']:.0f} / 2 000",
    str(multivariate_best["règle"]),
)

chart_data = summary.sort_values("moyenne_resilies").copy()
chart = px.bar(
    chart_data,
    x="moyenne_resilies",
    y="règle",
    color="type",
    orientation="h",
    error_x="ecart_type",
    color_discrete_map={"Univarié": "#31688e", "Multivarié": "#d1495b"},
    labels={
        "moyenne_resilies": "Résiliés moyens parmi 2 000",
        "règle": "Règle évaluée",
        "type": "Famille",
    },
)
chart.add_vline(
    x=random_reference,
    line_dash="dash",
    line_color="#e69f00",
    annotation_text="Référence aléatoire",
)
chart.update_layout(
    yaxis_title=None,
    xaxis_title="Résiliés retrouvés dans la cible de 2 000",
    legend_title=None,
)
st.plotly_chart(chart, width="stretch")

st.dataframe(format_rule_summary(summary), width="stretch", hide_index=True)

st.subheader("Repères C1 à C4")
c2_metrics = evaluate_business_rule(context["historical"])
c3_metrics = univariate_best
benchmark = [
    {
        "Ciblage": "C1 · aléatoire",
        "Résiliés / 2 000": random_reference,
        "Évaluation": "Espérance au taux historique global",
    },
    {
        "Ciblage": "C2 · métier",
        "Résiliés / 2 000": c2_metrics["top_target_churned"],
        "Évaluation": "Validation stratifiée de 25 % de 2025",
    },
    {
        "Ciblage": "C3 · profilé simple",
        "Résiliés / 2 000": c3_metrics["moyenne_resilies"],
        "Évaluation": "Moyenne des cinq plis de validation",
    },
    {
        "Ciblage": "Meilleure combinaison (exploratoire)",
        "Résiliés / 2 000": float(multivariate_best["moyenne_resilies"]),
        "Évaluation": "Moyenne des cinq plis de validation",
    },
]
if st.button(
    "Évaluer aussi C4 (modèle)",
    icon=":material/model_training:",
    key="compare_c4",
):
    st.session_state["comparison_c4_metrics"] = evaluate_model(
        context["historical"]
    )
if "comparison_c4_metrics" in st.session_state:
    c4_metrics = st.session_state["comparison_c4_metrics"]
    benchmark.append(
        {
            "Ciblage": "C4 · modèle supervisé",
            "Résiliés / 2 000": c4_metrics["top_target_churned"],
            "Évaluation": "Validation stratifiée distincte de 25 %",
        }
    )
st.dataframe(
    benchmark,
    width="stretch",
    hide_index=True,
    column_config={
        "Résiliés / 2 000": st.column_config.NumberColumn(format="%.1f"),
    },
)
st.caption(
    "C1, C2, C3 et C4 n'utilisent pas tous exactement le même découpage : "
    "les protocoles sont précisés dans la colonne d'évaluation et les détails."
)

with st.expander("Méthode et interprétation"):
    st.markdown(
        """
        - **Règles univariées** : les 14 critères simples de C3 sont testés
          séparément.
        - **Combinaisons exploratoires** : huit combinaisons de deux ou trois
          critères sont ajoutées, sans remplacer le C3 officiel.
        - **Validation** : cinq plis stratifiés et la même cible de 2 000 clients
          sont utilisés pour chaque règle.
        - **Lissage** : le taux de chaque profil est ramené vers le taux global
          historique afin d'éviter de surévaluer les profils rares.
        - **Limite** : choisir le meilleur résultat parmi plusieurs règles peut
          surestimer sa performance future. Les écarts ne sont pas une garantie
          et ne prouvent aucun lien de causalité.
        - **Comparaison C1–C4** : C1 est une espérance ; C2 et C4 utilisent un
          échantillon de validation distinct ; C3 et les règles combinées
          utilisent les plis de la comparaison.
        """
    )
    st.markdown("#### Pourquoi prétraiter dans un `Pipeline` ?")
    st.write(
        "Certaines transformations apprennent des paramètres : moyenne et "
        "écart-type pour la standardisation, médiane pour l'imputation, "
        "modalités pour le codage catégoriel. Ils doivent être estimés "
        "uniquement sur les données d'entraînement de chaque pli."
    )
    st.warning(
        "Si le prétraitement est appliqué à toutes les données avant la "
        "validation croisée, les observations du test ont déjà influencé "
        "le scaler ou l'imputer : c'est une fuite de données (data leakage). "
        "Le score obtenu est alors trop optimiste."
    )
    st.markdown("#### Validation croisée en cinq plis")
    st.write(
        "Avec cinq plis stratifiés, chaque observation sert une fois de test "
        "et quatre fois d'entraînement. Pour chaque pli, le pipeline apprend "
        "son prétraitement puis son modèle sur le train, puis estime les "
        "prédictions uniquement sur le test. Le score final est la moyenne "
        "des cinq scores."
    )
    st.markdown("#### Comparer plusieurs modèles avec plusieurs pipelines")
    st.code(
        """
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="constant",
                                  fill_value="<MANQUANT>")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

pipelines = {
    "Logit": Pipeline([
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "KNN": Pipeline([
        ("preprocessing", preprocessor),
        ("model", KNeighborsClassifier()),
    ]),
    "SVM": Pipeline([
        ("preprocessing", preprocessor),
        ("model", SVC(probability=True)),
    ]),
    "RF": Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestClassifier(random_state=12)),
    ]),
}

grids = {
    "Logit": {"model__C": [0.1, 1.0, 10.0]},
    "KNN": {"model__n_neighbors": [5, 11, 21]},
    "SVM": {"model__C": [0.1, 1.0, 10.0]},
    "RF": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [None, 10],
    },
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=12)
best_models = {}

for name, pipeline in pipelines.items():
    search = GridSearchCV(
        pipeline,
        grids[name],
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X, y)
    best_models[name] = search
    print(name, search.best_score_, search.best_params_)

best_name = max(
    best_models,
    key=lambda name: best_models[name].best_score_,
)
best_model = best_models[best_name].best_estimator_
""",
        language="python",
    )
    st.caption(
        "Dans ce schéma, un pipeline correspond à une chaîne complète "
        "prétraitement + modèle. Chaque modèle possède ses propres hyperparamètres "
        "testés par GridSearchCV et le même découpage de validation croisée."
    )
    st.caption(
        f"La référence aléatoire est d’environ {random_reference:.0f} résiliés "
        "sur 2 000 au taux historique actuel."
    )

"""Core preparation, evaluation, and campaign calculations for Scoree_final."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binomtest, chi2_contingency
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


TARGET = "flag_resiliation"
ID = "id_client"
REFERENCE_2025 = pd.Timestamp("2025-12-01")
REFERENCE_2026 = pd.Timestamp("2026-03-01")

EXCLUDED_FEATURES = {
    ID,
    "telephone_initial",
    "telephone_actuel",
    "enseigne",
    "duree_offre_initiale",
    "vol_appels_m2",
    "vol_appels_m3",
    "vol_data_m2",
    "vol_data_m3",
    "nb_sms_m2",
    "nb_sms_m3",
    "date_activation",
    "date_naissance",
    "date_fin_engagement",
    "date_dernier_reengagement",
    "code_postal",
    "nb_options_recalcule",
    TARGET,
}
CATEGORICAL_FEATURES = (
    "csp",
    "segment_valeur",
    "duree_offre_actuelle",
    "departement",
)


class DataValidationError(ValueError):
    """Raised when an input base does not match the notebook's data contract."""


def read_base(content: bytes, filename: str) -> pd.DataFrame:
    try:
        try:
            frame = pd.read_csv(
                BytesIO(content),
                sep=";",
                encoding="utf-8-sig",
                dtype={ID: "string", "code_postal": "string"},
                na_values=[""],
            )
        except UnicodeDecodeError:
            frame = pd.read_csv(
                BytesIO(content),
                sep=";",
                encoding="cp1252",
                dtype={ID: "string", "code_postal": "string"},
                na_values=[""],
            )
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(
            f"« {filename} » doit être un fichier CSV/TXT séparé par des points-virgules."
        ) from exc
    if frame.empty:
        raise DataValidationError(f"« {filename} » ne contient aucune ligne.")
    return frame


def validate_bases(historical: pd.DataFrame, application: pd.DataFrame) -> None:
    required = {
        ID,
        "code_postal",
        "date_naissance",
        "date_activation",
        "date_fin_engagement",
        "date_dernier_reengagement",
        "duree_offre_initiale",
        "duree_offre_actuelle",
        "csp",
        "segment_valeur",
        "enseigne",
        "telephone_initial",
        "telephone_actuel",
        "vol_appels_m1",
        "vol_appels_m3",
        "nb_sms_m1",
        "nb_sms_m2",
        "nb_sms_m3",
        "vol_data_m1",
        "vol_data_m3",
        "nb_options",
        "nb_migrations",
        "nb_reengagements",
        "flag_option_tv_illimitee",
        "flag_option_musique_illimitee",
        "flag_option_voyage",
        "flag_option_2_sim",
        "flag_option_antivirus",
    }
    for label, frame in (("2025", historical), ("2026", application)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise DataValidationError(
                f"Variables absentes dans la base {label} : {', '.join(missing)}."
            )

    if TARGET not in historical:
        raise DataValidationError(f"La base 2025 doit contenir « {TARGET} ».")
    if TARGET in application:
        raise DataValidationError(
            f"La base 2026 ne doit pas contenir « {TARGET} »."
        )
    if historical[ID].isna().any() or application[ID].isna().any():
        raise DataValidationError("Les identifiants clients ne doivent pas être vides.")

    target = pd.to_numeric(historical[TARGET], errors="coerce")
    invalid = target.notna() & ~target.isin([0, 1])
    if invalid.any():
        raise DataValidationError(f"« {TARGET} » doit être codée 0 ou 1.")

    historical_columns = set(historical.columns).difference({TARGET})
    application_columns = set(application.columns)
    if historical_columns != application_columns:
        only_2025 = sorted(historical_columns - application_columns)
        only_2026 = sorted(application_columns - historical_columns)
        raise DataValidationError(
            "Les colonnes explicatives doivent être identiques. "
            f"Uniquement en 2025 : {only_2025 or 'aucune'} ; "
            f"uniquement en 2026 : {only_2026 or 'aucune'}."
        )


def clean_deterministic(
    frame: pd.DataFrame, reference_date: pd.Timestamp
) -> pd.DataFrame:
    data = frame.drop_duplicates(subset=[ID]).copy().reset_index(drop=True)
    if TARGET in data:
        data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
        data = data.dropna(subset=[TARGET]).copy()
        data[TARGET] = data[TARGET].astype(int)

    date_columns = [
        "date_naissance",
        "date_activation",
        "date_fin_engagement",
        "date_dernier_reengagement",
    ]
    for column in date_columns:
        data[column] = pd.to_datetime(data[column], errors="coerce", dayfirst=True)

    postal_code = data["code_postal"].astype("string")
    data = data.loc[postal_code.str.len().ne(3).fillna(True)].copy()
    postal_code = data["code_postal"].astype("string")
    short_code = postal_code.str.len().eq(4).fillna(False)
    postal_code.loc[short_code] = postal_code.loc[short_code].str.zfill(5)
    data["code_postal"] = postal_code
    data["departement"] = postal_code.str[:2].fillna("Inconnu")

    plan_order = ["1H", "2H", "4H", "Illimité"]
    for column in ("duree_offre_initiale", "duree_offre_actuelle"):
        data[column] = pd.Categorical(
            data[column], categories=plan_order, ordered=True
        )

    data["age_non_renseigne"] = data["date_naissance"].isna().astype(int)
    data["nb_sms_m2_non_renseigne"] = data["nb_sms_m2"].isna().astype(int)
    data["sans_engagement"] = data["date_fin_engagement"].isna().astype(int)
    data["age"] = (
        (reference_date - data["date_naissance"]).dt.days / 365.25
    ).round(0)
    data["anciennete_client_mois"] = np.floor(
        (reference_date - data["date_activation"]).dt.days / 30.44
    )

    phone_order = {
        "Carte SIM seule": 0,
        "Bas de gamme": 1,
        "Milieu de gamme": 2,
        "Haut de gamme": 3,
    }
    data["evolution_gamme_telephone"] = (
        data["telephone_actuel"].map(phone_order)
        - data["telephone_initial"].map(phone_order)
    )
    data["evolution_appels"] = data["vol_appels_m1"] - data["vol_appels_m3"]
    data["evolution_sms"] = data["nb_sms_m1"] - data["nb_sms_m3"]
    data["evolution_data"] = data["vol_data_m1"] - data["vol_data_m3"]

    option_flags = [
        "flag_option_tv_illimitee",
        "flag_option_musique_illimitee",
        "flag_option_voyage",
        "flag_option_2_sim",
        "flag_option_antivirus",
    ]
    data["nb_options_recalcule"] = data[option_flags].sum(axis=1)
    return data


def learn_imputation_statistics(
    train: pd.DataFrame, department_minimum: int = 50
) -> dict[str, Any]:
    statistics: dict[str, Any] = {
        "age_median": train["age"].median(),
        "brand_frequency": train["enseigne"].value_counts(
            normalize=True, dropna=True
        ),
    }
    for column in ("evolution_appels", "evolution_sms", "evolution_data"):
        lower, upper = train[column].quantile([0.01, 0.99])
        statistics[f"{column}_lower"] = lower
        statistics[f"{column}_upper"] = upper
    department_counts = train["departement"].value_counts()
    statistics["common_departments"] = department_counts[
        department_counts >= department_minimum
    ].index.tolist()
    return statistics


def apply_imputations(
    features: pd.DataFrame,
    statistics: dict[str, Any],
    seed: int = 42,
) -> pd.DataFrame:
    data = features.copy()
    data["age"] = data["age"].fillna(statistics["age_median"])

    missing_brand = data["enseigne"].isna()
    if missing_brand.any():
        frequencies = statistics["brand_frequency"]
        if frequencies.empty:
            raise DataValidationError(
                "Aucune enseigne renseignée dans la base d’apprentissage."
            )
        generator = np.random.default_rng(seed)
        data.loc[missing_brand, "enseigne"] = generator.choice(
            frequencies.index,
            size=int(missing_brand.sum()),
            p=frequencies.to_numpy(),
        )
    data = data.drop(columns=["enseigne"])

    for column in ("evolution_appels", "evolution_sms", "evolution_data"):
        data[column] = data[column].clip(
            lower=statistics[f"{column}_lower"],
            upper=statistics[f"{column}_upper"],
        )
    data["departement"] = data["departement"].where(
        data["departement"].isin(statistics["common_departments"]), "Autre"
    )
    return data


def encode_woe(
    training: pd.Series,
    target: pd.Series,
    other: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    grouped = pd.DataFrame({"value": training, "target": target}).groupby(
        "value", dropna=True, observed=True
    )["target"].agg(["sum", "count"])
    positive = grouped["sum"] + 0.5
    negative = grouped["count"] - grouped["sum"] + 0.5
    total_positive = target.sum() + 0.5
    total_negative = len(target) - target.sum() + 0.5
    weights = np.log(
        (positive / total_positive) / (negative / total_negative)
    )
    training_encoded = training.astype("object").map(weights).fillna(0)
    other_encoded = other.astype("object").map(weights).fillna(0)
    return training_encoded, other_encoded, weights


def _make_models() -> dict[str, Any]:
    return {
        "Régression logistique": LogisticRegression(max_iter=2000),
        "Arbre de décision": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=100, random_state=42
        ),
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=50,
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        ),
    }


def table_deciles(target: pd.Series, probabilities: np.ndarray) -> pd.DataFrame:
    values = np.asarray(probabilities)
    labels = np.ceil(
        pd.Series(values).rank(method="first", ascending=False)
        / max(len(values), 1)
        * 10
    ).clip(1, 10)
    table = pd.DataFrame(
        {"target": np.asarray(target), "probability": values, "decile": labels}
    )
    result = (
        table.groupby("decile", as_index=False)
        .agg(resiliations=("target", "sum"), clients=("target", "size"))
        .sort_values("decile")
    )
    total_churn = result["resiliations"].sum()
    total_clients = result["clients"].sum()
    global_rate = total_churn / total_clients if total_clients else 0
    result["taux_resiliation"] = result["resiliations"] / result["clients"]
    result["lift"] = (
        result["taux_resiliation"] / global_rate if global_rate else 0
    )
    result["part_clients_cumulee"] = result["clients"].cumsum() / total_clients
    result["part_resiliations_cumulee"] = (
        result["resiliations"].cumsum() / total_churn if total_churn else 0
    )
    return result


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bin_count: int = 10
) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if not len(reference) or not len(current):
        raise ValueError("Le PSI nécessite deux distributions non vides.")

    quantiles = np.unique(
        np.quantile(reference, np.linspace(0, 1, bin_count + 1))
    )
    if len(quantiles) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
    reference_counts = np.histogram(reference, bins=edges)[0].astype(float)
    current_counts = np.histogram(current, bins=edges)[0].astype(float)
    epsilon = 1e-4
    reference_share = (reference_counts + epsilon) / (
        reference_counts.sum() + epsilon * len(reference_counts)
    )
    current_share = (current_counts + epsilon) / (
        current_counts.sum() + epsilon * len(current_counts)
    )
    return float(
        np.sum(
            (current_share - reference_share)
            * np.log(current_share / reference_share)
        )
    )


def categorical_associations(
    frame: pd.DataFrame, target: pd.Series
) -> pd.DataFrame:
    rows = []
    for column in (
        "csp",
        "segment_valeur",
        "enseigne",
        "duree_offre_initiale",
        "duree_offre_actuelle",
    ):
        if column not in frame:
            continue
        values = frame[column].astype("string").fillna("Manquant")
        table = pd.crosstab(values, target)
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi_square = chi2_contingency(table)[0]
        count = table.to_numpy().sum()
        rows_count, columns_count = table.shape
        cramers = np.sqrt(
            chi_square / (count * (min(rows_count, columns_count) - 1))
        )
        tschuprow = np.sqrt(
            chi_square
            / (count * np.sqrt((rows_count - 1) * (columns_count - 1)))
        )
        iv_table = table.rename(columns={0: "active", 1: "churned"})
        active = iv_table.get("active", pd.Series(0, index=iv_table.index))
        churned = iv_table.get("churned", pd.Series(0, index=iv_table.index))
        active_share = (active + 0.5) / (active.sum() + 0.5 * len(active))
        churned_share = (churned + 0.5) / (churned.sum() + 0.5 * len(churned))
        information_value = float(
            ((churned_share - active_share) * np.log(churned_share / active_share)).sum()
        )
        rows.append(
            {
                "variable": column,
                "v_cramer": cramers,
                "t_tschuprow": tschuprow,
                "information_value": information_value,
            }
        )
    return pd.DataFrame(rows).sort_values("t_tschuprow", ascending=False)


def quantitative_associations(
    frame: pd.DataFrame, target: pd.Series
) -> pd.DataFrame:
    columns = [
        "age",
        "nb_options",
        "vol_appels_m1",
        "nb_sms_m1",
        "vol_data_m1",
        "nb_migrations",
        "nb_reengagements",
        "evolution_appels",
        "evolution_sms",
        "evolution_data",
        "evolution_gamme_telephone",
        "anciennete_client_mois",
    ]
    rows = []
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.notna() & target.notna()
        values, labels = values.loc[valid], target.loc[valid]
        positive = values.loc[labels.eq(1)]
        negative = values.loc[labels.eq(0)]
        if positive.empty or negative.empty:
            continue
        total_variance = ((values - values.mean()) ** 2).sum()
        between_variance = sum(
            int((labels == group).sum())
            * (values.loc[labels.eq(group)].mean() - values.mean()) ** 2
            for group in labels.unique()
        )
        pooled = np.sqrt(
            (
                (len(negative) - 1) * negative.var(ddof=1)
                + (len(positive) - 1) * positive.var(ddof=1)
            )
            / max(len(negative) + len(positive) - 2, 1)
        )
        rows.append(
            {
                "variable": column,
                "ks": stats.ks_2samp(positive, negative).statistic,
                "eta2": between_variance / total_variance
                if total_variance
                else 0,
                "cohens_d": (positive.mean() - negative.mean()) / pooled
                if pooled
                else 0,
            }
        )
    return pd.DataFrame(rows).sort_values("ks", ascending=False)


def categorical_profile(
    frame: pd.DataFrame, variable: str, target: pd.Series
) -> pd.DataFrame:
    values = frame[variable].astype("string").fillna("Manquant")
    table = pd.DataFrame({"modalite": values, "target": target.to_numpy()})
    result = (
        table.groupby("modalite", dropna=False)["target"]
        .agg(clients="size", resiliations="sum")
        .reset_index()
    )
    result["taux_resiliation"] = result["resiliations"] / result["clients"]
    return result.sort_values("taux_resiliation", ascending=False)


def analyze_bases(
    historical_raw: pd.DataFrame, application_raw: pd.DataFrame
) -> dict[str, Any]:
    validate_bases(historical_raw, application_raw)
    historical = clean_deterministic(historical_raw, REFERENCE_2025)
    application = clean_deterministic(application_raw, REFERENCE_2026)
    if historical[TARGET].nunique() != 2:
        raise DataValidationError(
            "La base 2025 doit contenir des clients actifs et résiliés."
        )

    features = [
        column
        for column in historical.columns
        if column not in EXCLUDED_FEATURES
    ]
    if not features or any(
        column not in application.columns for column in features
    ):
        raise DataValidationError(
            "Les variables explicatives ne sont pas compatibles entre les bases."
        )
    x = historical[features + ["enseigne"]].copy()
    y = historical[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    imputation_statistics = learn_imputation_statistics(x_train)
    train_clean = apply_imputations(x_train, imputation_statistics)
    test_clean = apply_imputations(x_test, imputation_statistics)

    woe_maps: dict[str, pd.Series] = {}
    train_encoded, test_encoded = train_clean.copy(), test_clean.copy()
    for column in CATEGORICAL_FEATURES:
        train_encoded[column], test_encoded[column], woe_maps[column] = encode_woe(
            train_clean[column], y_train, test_clean[column]
        )

    medians = train_encoded.median(numeric_only=True)
    train_encoded = train_encoded.fillna(medians).fillna(0)
    test_encoded = test_encoded.fillna(medians).fillna(0)
    if not all(pd.api.types.is_numeric_dtype(train_encoded[c]) for c in train_encoded):
        raise DataValidationError(
            "Une variable explicative reste catégorielle après l’encodage WOE."
        )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_encoded)
    test_scaled = scaler.transform(test_encoded)
    models = _make_models()
    test_scores: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if name == "Régression logistique":
            model.fit(train_scaled, y_train)
            test_scores[name] = model.predict_proba(test_scaled)[:, 1]
        else:
            model.fit(train_encoded, y_train)
            test_scores[name] = model.predict_proba(test_encoded)[:, 1]

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cross_validation: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model_input = train_scaled if name == "Régression logistique" else train_encoded
        cross_validation[name] = cross_val_score(
            model,
            model_input,
            y_train,
            cv=folds,
            scoring="roc_auc",
            n_jobs=1,
        )

    model_metrics = pd.DataFrame(
        [
            {
                "Modèle": name,
                "AUC test": roc_auc_score(y_test, probabilities),
                "AUC CV moyenne": cross_validation[name].mean(),
                "Écart-type CV": cross_validation[name].std(),
            }
            for name, probabilities in test_scores.items()
        ]
    ).sort_values("AUC test", ascending=False)
    best_model_name = str(model_metrics.iloc[0]["Modèle"])
    best_test_scores = test_scores[best_model_name]
    decision_threshold = float(y_train.mean())
    prediction = (best_test_scores >= decision_threshold).astype(int)
    confusion = pd.crosstab(
        pd.Series(y_test.to_numpy(), name="Réel"),
        pd.Series(prediction, name="Prédit"),
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    first, second = model_metrics["Modèle"].iloc[:2].tolist()
    first_prediction = (test_scores[first] >= decision_threshold).astype(int)
    second_prediction = (test_scores[second] >= decision_threshold).astype(int)
    first_correct = first_prediction == y_test.to_numpy()
    second_correct = second_prediction == y_test.to_numpy()
    first_only = int((first_correct & ~second_correct).sum())
    second_only = int((~first_correct & second_correct).sum())
    discordant = first_only + second_only
    mcnemar_pvalue = (
        float(binomtest(first_only, discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )

    def transform_for_scoring(cleaned: pd.DataFrame) -> pd.DataFrame:
        raw_features = cleaned[features + ["enseigne"]].copy()
        transformed = apply_imputations(raw_features, imputation_statistics)
        for column, mapping in woe_maps.items():
            transformed[column] = (
                transformed[column].astype("object").map(mapping).fillna(0)
            )
        return transformed[features].fillna(medians).fillna(0)

    application_features = transform_for_scoring(application)
    historical_features = transform_for_scoring(historical)

    def predict(model_input: pd.DataFrame) -> np.ndarray:
        if best_model_name == "Régression logistique":
            model_input = pd.DataFrame(
                scaler.transform(model_input),
                columns=features,
                index=model_input.index,
            )
        return models[best_model_name].predict_proba(model_input)[:, 1]

    application_scores = predict(application_features)
    historical_scores = predict(historical_features)
    scored_application = application[[ID]].copy()
    scored_application["score"] = application_scores
    scored_application["decile"] = np.ceil(
        pd.Series(application_scores).rank(method="first", ascending=False)
        / max(len(application_scores), 1)
        * 10
    ).clip(1, 10).astype(int).to_numpy()
    scored_historical = historical[[ID, TARGET]].copy()
    scored_historical["score"] = historical_scores

    threshold_metrics = {
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
    }

    return {
        "historical_raw": historical_raw,
        "application_raw": application_raw,
        "historical": historical,
        "application": application,
        "features": features,
        "train_features": train_clean,
        "train_eda": train_clean.assign(
            **{TARGET: y_train, "enseigne": x_train["enseigne"]}
        ),
        "train_raw": x_train,
        "train_target": y_train,
        "test_target": y_test,
        "train_encoded": train_encoded,
        "models": models,
        "scaler": scaler,
        "model_metrics": model_metrics.reset_index(drop=True),
        "cross_validation": cross_validation,
        "test_scores": test_scores,
        "best_model_name": best_model_name,
        "best_test_scores": best_test_scores,
        "threshold": decision_threshold,
        "confusion": confusion,
        "threshold_metrics": threshold_metrics,
        "mcnemar": {
            "models": (first, second),
            "first_only": first_only,
            "second_only": second_only,
            "pvalue": mcnemar_pvalue,
        },
        "test_deciles": table_deciles(y_test, best_test_scores),
        "scored_application": scored_application,
        "scored_historical": scored_historical,
        "psi": population_stability_index(best_test_scores, application_scores),
        "option_mismatch_rate": float(
            (historical["nb_options"] != historical["nb_options_recalcule"]).mean()
        ),
        "option_ge_flags_rate": float(
            (historical["nb_options"] >= historical["nb_options_recalcule"]).mean()
        ),
        "missing_values": {
            "historical": int(historical_raw.isna().sum().sum()),
            "application": int(application_raw.isna().sum().sum()),
            "train_after_imputation": int(train_encoded.isna().sum().sum()),
            "test_after_imputation": int(test_encoded.isna().sum().sum()),
        },
    }

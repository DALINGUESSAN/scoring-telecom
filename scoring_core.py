"""Reusable data preparation, targeting, and validation routines."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


HISTORICAL_DATE = pd.Timestamp("2025-12-31")
APPLICATION_DATE = pd.Timestamp("2026-03-31")
TARGET_COLUMN = "flag_resiliation"
ID_COLUMN = "id_client"
TARGET_COUNT = 2_000
RANDOM_STATE = 12_032_001
PROFILE_SEED = 20_261_030
HOLDOUT_SEED = 20_261_101
SMOOTHING_STRENGTH = 100


class DataValidationError(ValueError):
    """Raised when an input file does not meet the project data contract."""


@dataclass(frozen=True)
class DatasetSummary:
    historical_rows: int
    application_rows: int
    churned: int
    active: int
    churn_rate: float
    historical_columns: int
    application_columns: int
    historical_missing_cells: int
    application_missing_cells: int


def read_base(content: bytes, filename: str) -> pd.DataFrame:
    """Read one semicolon-separated telecom base while preserving identifiers."""
    try:
        frame = pd.read_csv(
            BytesIO(content),
            sep=";",
            encoding="cp1252",
            na_values=[""],
            dtype={ID_COLUMN: "string", "code_postal": "string"},
        )
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(
            f"Impossible de lire « {filename} » comme fichier Windows-1252 séparé par des points-virgules."
        ) from exc

    if frame.empty:
        raise DataValidationError(f"Le fichier « {filename} » ne contient aucune ligne.")

    date_columns = [column for column in frame if column.lower().startswith("date")]
    for column in date_columns:
        frame[column] = pd.to_datetime(frame[column], dayfirst=True, errors="coerce")

    for column in frame:
        if column.lower().startswith("flag_"):
            values = frame[column].astype("string").str.strip()
            frame[column] = values.str.replace(r"\.0$", "", regex=True)
        elif column not in date_columns and column not in {ID_COLUMN, "code_postal"}:
            if pd.api.types.is_object_dtype(frame[column]):
                frame[column] = frame[column].astype("string")

    return frame


def validate_bases(historical: pd.DataFrame, application: pd.DataFrame) -> None:
    """Validate identifiers, target coding, and feature compatibility."""
    required = {ID_COLUMN}
    for label, frame in (("2025", historical), ("2026", application)):
        missing = required.difference(frame.columns)
        if missing:
            raise DataValidationError(
                f"Variable(s) obligatoire(s) absente(s) dans la base {label} : "
                f"{', '.join(sorted(missing))}."
            )
        if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
            raise DataValidationError(
                f"Les identifiants de la base {label} doivent être présents et uniques."
            )

    if TARGET_COLUMN not in historical:
        raise DataValidationError("La base 2025 doit contenir flag_resiliation.")
    if TARGET_COLUMN in application:
        raise DataValidationError(
            "La base 2026 ne doit pas contenir flag_resiliation : la cible future est inconnue."
        )

    target = historical[TARGET_COLUMN].astype("string")
    if target.isna().any() or not target.isin(["0", "1"]).all():
        raise DataValidationError(
            "flag_resiliation doit être renseignée et codée uniquement 0 ou 1."
        )

    historical_features = set(historical.columns).difference({TARGET_COLUMN})
    application_features = set(application.columns)
    if historical_features != application_features:
        only_2025 = sorted(historical_features - application_features)
        only_2026 = sorted(application_features - historical_features)
        raise DataValidationError(
            "Les bases doivent avoir les mêmes variables hors cible. "
            f"Uniquement en 2025 : {only_2025 or 'aucune'} ; "
            f"uniquement en 2026 : {only_2026 or 'aucune'}."
        )


def summarize_bases(
    historical: pd.DataFrame, application: pd.DataFrame
) -> DatasetSummary:
    target = historical[TARGET_COLUMN].astype("string")
    churned = int(target.eq("1").sum())
    return DatasetSummary(
        historical_rows=len(historical),
        application_rows=len(application),
        churned=churned,
        active=int(target.eq("0").sum()),
        churn_rate=churned / len(historical),
        historical_columns=historical.shape[1],
        application_columns=application.shape[1],
        historical_missing_cells=int(historical.isna().sum().sum()),
        application_missing_cells=int(application.isna().sum().sum()),
    )


def engineer_timing_features(
    frame: pd.DataFrame, snapshot_date: pd.Timestamp
) -> pd.DataFrame:
    """Add interpretable elapsed-time features, without changing source columns."""
    result = frame.copy()
    date_mapping = {
        "date_naissance": "age_annees",
        "date_activation": "anciennete_jours",
    }
    for date_column, feature in date_mapping.items():
        if date_column in result:
            dates = pd.to_datetime(result[date_column], errors="coerce")
            days = (snapshot_date - dates).dt.days
            result[feature] = days / 365.25 if feature == "age_annees" else days

    if "date_fin_engagement" in result:
        end_date = pd.to_datetime(result["date_fin_engagement"], errors="coerce")
        result["jours_avant_fin_engagement"] = (end_date - snapshot_date).dt.days
    if "date_dernier_reengagement" in result:
        reengagement_date = pd.to_datetime(
            result["date_dernier_reengagement"], errors="coerce"
        )
        result["jours_depuis_reengagement"] = (
            snapshot_date - reengagement_date
        ).dt.days

    for name in ("appels", "sms", "data"):
        previous = f"vol_{name}_m3" if name != "sms" else "nb_sms_m3"
        current = f"vol_{name}_m1" if name != "sms" else "nb_sms_m1"
        if previous in result and current in result:
            result[f"variation_{name}"] = result[current] - result[previous]
            result[f"variation_relative_{name}"] = result[f"variation_{name}"] / (
                result[previous].abs() + 1
            )
    return result


def quantile_classify(
    reference: pd.Series,
    application: pd.Series,
    class_count: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Create common quantile-derived intervals from the historical series."""
    reference_values = pd.to_numeric(reference, errors="coerce")
    application_values = pd.to_numeric(application, errors="coerce")
    quantiles = reference_values.dropna().quantile(
        np.linspace(0, 1, class_count + 1)[1:-1]
    )
    edges = np.unique(np.concatenate(([-np.inf], quantiles.to_numpy(), [np.inf])))
    if len(edges) < 3:
        raise DataValidationError(
            "Impossible de créer des classes de valeurs distinctes pour cette variable."
        )
    return (
        pd.cut(reference_values, bins=edges, include_lowest=True),
        pd.cut(application_values, bins=edges, include_lowest=True),
    )


def make_profile_features(
    historical: pd.DataFrame, application: pd.DataFrame
) -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, list[str]]
]:
    """Prepare a shared feature set for the univariate/multivariate comparisons."""
    historical_features = engineer_timing_features(historical, HISTORICAL_DATE)
    application_features = engineer_timing_features(application, APPLICATION_DATE)

    continuous = {
        "age_annees": "classe_age",
        "anciennete_jours": "classe_anciennete",
        "jours_avant_fin_engagement": "classe_echeance",
        "vol_appels_m1": "classe_appels_m1",
        "nb_sms_m1": "classe_sms_m1",
        "vol_data_m1": "classe_data_m1",
    }
    for feature, class_column in continuous.items():
        if feature in historical_features and feature in application_features:
            train_class, apply_class = quantile_classify(
                historical_features[feature], application_features[feature]
            )
            historical_features[class_column] = train_class.astype("string")
            application_features[class_column] = apply_class.astype("string")

    candidates: dict[str, list[str]] = {
        "Segment de valeur": ["segment_valeur"],
        "CSP": ["csp"],
        "Durée de l'offre actuelle": ["duree_offre_actuelle"],
        "Téléphone actuel": ["telephone_actuel"],
        "Baisse de forfait": ["flag_migration_baisse"],
        "Nombre de migrations": ["nb_migrations"],
        "Nombre de réengagements": ["nb_reengagements"],
        "Nombre d'options": ["nb_options"],
        "Âge (classes)": ["classe_age"],
        "Ancienneté (classes)": ["classe_anciennete"],
        "Échéance d'engagement (classes)": ["classe_echeance"],
        "Appels du mois 1 (classes)": ["classe_appels_m1"],
        "SMS du mois 1 (classes)": ["classe_sms_m1"],
        "Data du mois 1 (classes)": ["classe_data_m1"],
    }
    candidates = {
        name: columns
        for name, columns in candidates.items()
        if all(
            column in historical_features and column in application_features
            for column in columns
        )
    }
    if not candidates:
        raise DataValidationError(
            "Aucune variable commune exploitable pour les analyses de profil."
        )
    return historical_features, application_features, candidates


def profile_key(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    if not columns:
        raise ValueError("Un profil doit contenir au moins une variable.")
    values = frame[list(columns)].astype("string").fillna("<MANQUANT>")
    key = values[columns[0]]
    for column in columns[1:]:
        key = key.str.cat(values[column], sep=" | ")
    return key


def smoothed_profile_rates(
    frame: pd.DataFrame,
    target: np.ndarray,
    columns: Sequence[str],
    smoothing_strength: float = SMOOTHING_STRENGTH,
) -> tuple[pd.Series, float]:
    global_rate = float(np.mean(target))
    rates = pd.DataFrame(
        {"profile": profile_key(frame, columns).to_numpy(), "churned": target}
    ).groupby("profile")["churned"].agg(["sum", "count"])
    rates["score"] = (rates["sum"] + smoothing_strength * global_rate) / (
        rates["count"] + smoothing_strength
    )
    return rates["score"], global_rate


def rank_top_indices(
    scores: Iterable[float],
    count: int = TARGET_COUNT,
    tie_breaker: np.ndarray | None = None,
) -> np.ndarray:
    score_array = np.asarray(list(scores), dtype=float)
    score_array = np.nan_to_num(score_array, nan=-np.inf)
    if tie_breaker is None:
        tie_breaker = np.arange(len(score_array), dtype=float)
    tie_array = np.asarray(tie_breaker)
    if len(tie_array) != len(score_array):
        raise ValueError("Le vecteur de départage doit avoir la même taille que les scores.")
    return np.lexsort((tie_array, -score_array))[: min(count, len(score_array))]


def stratified_fold_ids(
    target: np.ndarray, fold_count: int = 5, seed: int = RANDOM_STATE
) -> np.ndarray:
    folds = np.empty(len(target), dtype=int)
    splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    for fold_id, (_, validation_indices) in enumerate(
        splitter.split(np.zeros(len(target)), target)
    ):
        folds[validation_indices] = fold_id
    return folds


def evaluate_profile_rules(
    historical_features: pd.DataFrame,
    target: np.ndarray,
    candidates: Mapping[str, Sequence[str]],
    target_count: int = TARGET_COUNT,
    fold_count: int = 5,
    seed: int = PROFILE_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Compare single-variable or combined categorical profiles out of fold."""
    if len(target) < fold_count:
        raise DataValidationError("La base historique est trop petite pour la validation croisée.")

    folds = stratified_fold_ids(target, fold_count, seed)
    keys_by_rule = {
        name: profile_key(historical_features, columns).to_numpy()
        for name, columns in candidates.items()
        if columns
    }
    records: list[dict[str, object]] = []
    for name, columns in candidates.items():
        if not columns:
            continue
        profile_keys = keys_by_rule[name]
        for fold_id in range(fold_count):
            train_mask = folds != fold_id
            validation_mask = folds == fold_id
            validation_target = target[validation_mask]
            training = pd.DataFrame(
                {
                    "profile": profile_keys[train_mask],
                    "churned": target[train_mask],
                }
            )
            rates = training.groupby("profile", sort=False)["churned"].agg(
                ["sum", "count"]
            )
            global_rate = float(target[train_mask].mean())
            rates["score"] = (
                rates["sum"] + SMOOTHING_STRENGTH * global_rate
            ) / (rates["count"] + SMOOTHING_STRENGTH)
            scores = (
                pd.Series(profile_keys[validation_mask])
                .map(rates["score"])
                .fillna(global_rate)
                .to_numpy()
            )
            tie_breaker = np.random.default_rng(seed + fold_id).random(len(scores))
            top = rank_top_indices(scores, target_count, tie_breaker)
            records.append(
                {
                    "règle": name,
                    "nombre_variables": len(columns),
                    "pli": fold_id + 1,
                    "résiliés_dans_2000": int(validation_target[top].sum()),
                    "taux_dans_cible": float(validation_target[top].mean()),
                }
            )

    folds_frame = pd.DataFrame.from_records(records)
    summary = (
        folds_frame.groupby(["règle", "nombre_variables"], as_index=False)
        .agg(
            moyenne_resilies=("résiliés_dans_2000", "mean"),
            ecart_type=("résiliés_dans_2000", "std"),
            minimum=("résiliés_dans_2000", "min"),
            maximum=("résiliés_dans_2000", "max"),
            taux_moyen=("taux_dans_cible", "mean"),
        )
        .sort_values("moyenne_resilies", ascending=False)
        .reset_index(drop=True)
    )
    return folds_frame, summary, folds


def make_multivariate_candidates(
    available_univariate: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Return a short, explicit list of interpretable feature combinations."""
    reverse_lookup = {
        columns[0]: name for name, columns in available_univariate.items()
    }
    proposals = [
        ("Segment + réengagements", ["segment_valeur", "nb_reengagements"]),
        ("Segment + baisse de forfait", ["segment_valeur", "flag_migration_baisse"]),
        ("CSP + baisse de forfait", ["csp", "flag_migration_baisse"]),
        ("Appels + ancienneté", ["classe_appels_m1", "classe_anciennete"]),
        ("Appels + échéance", ["classe_appels_m1", "classe_echeance"]),
        ("Data + âge", ["classe_data_m1", "classe_age"]),
        ("SMS + réengagements", ["classe_sms_m1", "nb_reengagements"]),
        (
            "Segment + appels + réengagements",
            ["segment_valeur", "classe_appels_m1", "nb_reengagements"],
        ),
    ]
    available_columns = set(reverse_lookup)
    return {
        name: columns
        for name, columns in proposals
        if set(columns).issubset(available_columns)
    }


def score_application(
    historical_features: pd.DataFrame,
    application_features: pd.DataFrame,
    target: np.ndarray,
    columns: Sequence[str],
    smoothing_strength: float = SMOOTHING_STRENGTH,
) -> tuple[np.ndarray, pd.DataFrame]:
    rates, global_rate = smoothed_profile_rates(
        historical_features, target, columns, smoothing_strength
    )
    scores = profile_key(application_features, columns).map(rates)
    scores = scores.fillna(global_rate).to_numpy(dtype=float)
    rate_table = rates.rename("score_lissé").to_frame().sort_values(
        "score_lissé", ascending=False
    )
    return scores, rate_table


def build_c1(
    application: pd.DataFrame,
    target_count: int = TARGET_COUNT,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    if len(application) < target_count:
        raise DataValidationError("La base 2026 contient moins de 2 000 clients.")
    return application.sample(n=target_count, random_state=seed)[[ID_COLUMN]].reset_index(
        drop=True
    )


def build_c2(
    application: pd.DataFrame,
    target_count: int = TARGET_COUNT,
    reference_date: pd.Timestamp = APPLICATION_DATE,
) -> tuple[pd.DataFrame, int]:
    if "date_fin_engagement" not in application:
        raise DataValidationError("date_fin_engagement est nécessaire au ciblage C2.")
    days_to_end = (
        pd.to_datetime(application["date_fin_engagement"], errors="coerce")
        - reference_date
    ).dt.days
    eligible = application.loc[days_to_end.notna() & days_to_end.le(120)].copy()
    eligible["proximite_echeance"] = days_to_end.loc[eligible.index].abs()
    if len(eligible) < target_count:
        raise DataValidationError(
            f"La règle C2 ne retient que {len(eligible)} clients, moins que {target_count}."
        )
    selected = eligible.sort_values(
        ["proximite_echeance", ID_COLUMN], kind="mergesort"
    ).head(target_count)[[ID_COLUMN]]
    return selected.reset_index(drop=True), len(eligible)


def evaluate_c2_historical(
    historical: pd.DataFrame,
    target_count: int = TARGET_COUNT,
    seed: int = HOLDOUT_SEED,
) -> dict[str, float]:
    """Measure the business rule on a stratified 25% historical holdout."""
    target = historical[TARGET_COLUMN].astype("string").eq("1").astype(int).to_numpy()
    _, validation_indices = train_test_split(
        np.arange(len(target)),
        test_size=0.25,
        stratify=target,
        random_state=seed,
    )
    validation = historical.iloc[validation_indices].copy()
    selected, eligible_count = build_c2(
        validation,
        target_count=target_count,
        reference_date=HISTORICAL_DATE,
    )
    observed = validation.set_index(ID_COLUMN)[TARGET_COLUMN].astype("string")
    selected_target = selected[ID_COLUMN].map(observed).eq("1")
    return {
        "validation_rows": float(len(validation)),
        "validation_churned": float(target[validation_indices].sum()),
        "eligible_clients": float(eligible_count),
        "top_target_churned": float(selected_target.sum()),
        "top_target_rate": float(selected_target.mean()),
    }


def build_c3(
    historical_features: pd.DataFrame,
    application_features: pd.DataFrame,
    application: pd.DataFrame,
    target: np.ndarray,
    univariate_summary: pd.DataFrame,
    candidates: Mapping[str, Sequence[str]],
    target_count: int = TARGET_COUNT,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    best_name = str(univariate_summary.iloc[0]["règle"])
    selected_columns = candidates[best_name]
    scores, rate_table = score_application(
        historical_features, application_features, target, selected_columns
    )
    tie_breaker = np.random.default_rng(seed).random(len(scores))
    selected_indices = rank_top_indices(scores, target_count, tie_breaker)
    return (
        application.iloc[selected_indices][[ID_COLUMN]].reset_index(drop=True),
        best_name,
        rate_table,
    )


def categorical_profile(
    frame: pd.DataFrame,
    variable: str,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, float]]:
    categories = frame[variable].astype("string").fillna("<MANQUANT>")
    target = frame[target_column].astype("string")
    table = pd.crosstab(categories, target).reindex(columns=["0", "1"], fill_value=0)
    table.index.name = variable
    result = pd.DataFrame(
        {
            "clients": table.sum(axis=1),
            "résiliés": table["1"],
            "actifs": table["0"],
        }
    )
    result["part_base"] = result["clients"] / result["clients"].sum()
    result["part_des_résiliés"] = result["résiliés"] / max(int(table["1"].sum()), 1)
    result["taux_résiliation"] = result["résiliés"] / result["clients"]
    total = int(result["clients"].sum())
    churned_total = int(result["résiliés"].sum())
    active_total = int(result["actifs"].sum())
    global_rate = churned_total / total
    expected_variance = (
        result["clients"] * global_rate * (1 - global_rate) * (total - result["clients"])
        / max(total - 1, 1)
    )
    result["valeur_test"] = np.divide(
        result["résiliés"] - result["clients"] * global_rate,
        np.sqrt(expected_variance),
        out=np.full(len(result), np.nan),
        where=expected_variance.to_numpy() > 0,
    )
    result["cohen_h"] = (
        2 * np.arcsin(np.sqrt(result["taux_résiliation"]))
        - 2 * np.arcsin(np.sqrt(global_rate))
    )
    category_count = max(len(result), 1)
    churn_share = (result["résiliés"] + 0.5) / (
        churned_total + 0.5 * category_count
    )
    active_share = (result["actifs"] + 0.5) / (
        active_total + 0.5 * category_count
    )
    result["woe_risque"] = np.log(churn_share / active_share)
    result["contribution_iv"] = (
        (churn_share - active_share) * result["woe_risque"]
    )
    result = result.sort_values("taux_résiliation", ascending=False)

    if table.shape[0] > 1 and table.shape[1] > 1:
        chi2, p_value, degrees, _ = stats.chi2_contingency(table)
        sample_size = int(table.to_numpy().sum())
        rows, columns = table.shape
        cramers_v = float(
            np.sqrt(chi2 / (sample_size * min(rows - 1, columns - 1)))
        )
        tschuprow_t = float(
            np.sqrt(
                chi2
                / (sample_size * np.sqrt((rows - 1) * (columns - 1)))
            )
        )
    else:
        chi2, p_value, degrees, cramers_v, tschuprow_t = (
            np.nan,
            np.nan,
            0,
            np.nan,
            np.nan,
        )
    return result, {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "degrees": float(degrees),
        "cramers_v": cramers_v,
        "tschuprow_t": tschuprow_t,
        "information_value": float(result["contribution_iv"].sum()),
    }


def numeric_profile(
    frame: pd.DataFrame,
    variable: str,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, float]]:
    data = frame[[target_column, variable]].copy()
    data[target_column] = data[target_column].astype("string")
    data[variable] = pd.to_numeric(data[variable], errors="coerce")
    data = data.loc[np.isfinite(data[variable]) & data[target_column].notna()]
    groups = {
        label: data.loc[data[target_column].astype("string").eq(label), variable].to_numpy()
        for label in ("0", "1")
    }
    summary = data.groupby(target_column, observed=True)[variable].agg(
        ["count", "mean", "std", "min", "median", "max"]
    )
    summary["q1"] = data.groupby(target_column, observed=True)[variable].quantile(0.25)
    summary["q3"] = data.groupby(target_column, observed=True)[variable].quantile(0.75)
    summary = summary.rename(
        index={"0": "Actifs (0)", "1": "Résiliés (1)"},
        columns={
            "count": "clients",
            "mean": "moyenne",
            "std": "écart_type",
            "min": "minimum",
            "median": "médiane",
            "max": "maximum",
            "q1": "Q1",
            "q3": "Q3",
        },
    )
    active, churned = groups["0"], groups["1"]
    if len(active) > 1 and len(churned) > 1:
        welch = stats.ttest_ind(churned, active, equal_var=False)
        mann_whitney = stats.mannwhitneyu(
            churned, active, alternative="two-sided"
        )
        ks = stats.ks_2samp(churned, active)
        pooled_variance = (
            (len(active) - 1) * np.var(active, ddof=1)
            + (len(churned) - 1) * np.var(churned, ddof=1)
        ) / (len(active) + len(churned) - 2)
        cohens_d = (
            (churned.mean() - active.mean()) / np.sqrt(pooled_variance)
            if pooled_variance > 0
            else np.nan
        )
        all_values = data[variable].to_numpy()
        overall_mean = all_values.mean()
        group_means = data.groupby(target_column, observed=True)[variable].mean()
        ss_between = sum(
            len(groups[label]) * (group_means.loc[label] - overall_mean) ** 2
            for label in ("0", "1")
        )
        ss_total = np.sum((all_values - overall_mean) ** 2)
        eta_squared = float(ss_between / ss_total) if ss_total > 0 else np.nan
        confidence_intervals = {}
        for label, values in groups.items():
            standard_error = stats.sem(values)
            margin = (
                stats.t.ppf(0.975, len(values) - 1) * standard_error
                if len(values) > 1
                else np.nan
            )
            confidence_intervals[label] = (
                float(np.mean(values) - margin),
                float(np.mean(values) + margin),
            )
        summary_to_target = {"Actifs (0)": "0", "Résiliés (1)": "1"}
        summary["IC95_inf"] = [
            confidence_intervals[summary_to_target[str(label)]][0]
            for label in summary.index
        ]
        summary["IC95_sup"] = [
            confidence_intervals[summary_to_target[str(label)]][1]
            for label in summary.index
        ]
        tests = {
            "welch_t": float(welch.statistic),
            "welch_p": float(welch.pvalue),
            "mann_whitney_u": float(mann_whitney.statistic),
            "mann_whitney_p": float(mann_whitney.pvalue),
            "ks_d": float(ks.statistic),
            "ks_p": float(ks.pvalue),
            "cohens_d": float(cohens_d),
            "eta_squared": eta_squared,
        }
    else:
        tests = {
            key: np.nan
            for key in (
                "welch_t",
                "welch_p",
                "mann_whitney_u",
                "mann_whitney_p",
                "ks_d",
                "ks_p",
                "cohens_d",
                "eta_squared",
            )
        }
    return summary, tests


def make_model_features(frame: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    data = engineer_timing_features(frame, snapshot_date)
    for column in (
        "id_client",
        "flag_resiliation",
        "code_postal",
        "date_naissance",
        "date_activation",
        "date_fin_engagement",
        "date_dernier_reengagement",
    ):
        data = data.drop(columns=column, errors="ignore")

    for column in data.select_dtypes(include=["object", "string", "category"]).columns:
        values = data[column].astype(object)
        data[column] = values.where(values.notna(), np.nan)
    numeric_columns = data.select_dtypes(include=["number"]).columns
    data[numeric_columns] = data[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return data


def train_and_evaluate_c4(
    historical: pd.DataFrame,
    target_count: int = TARGET_COUNT,
    seed: int = RANDOM_STATE,
) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    """Train a gradient-boosting baseline and produce a 2025 holdout score."""
    target = historical[TARGET_COLUMN].astype("string").eq("1").astype(int).to_numpy()
    features = make_model_features(historical, HISTORICAL_DATE)
    train_indices, validation_indices = train_test_split(
        np.arange(len(target)),
        test_size=0.25,
        stratify=target,
        random_state=seed,
    )
    x_train = features.iloc[train_indices]
    x_validation = features.iloc[validation_indices]
    y_train, y_validation = target[train_indices], target[validation_indices]

    categorical = list(
        x_train.select_dtypes(include=["object", "string", "category"]).columns
    )
    numerical = list(x_train.select_dtypes(include=["number"]).columns)
    transformers: list[tuple[str, object, list[str]]] = []
    if numerical:
        transformers.append(
            (
                "numerical",
                SimpleImputer(strategy="median", add_indicator=True),
                numerical,
            )
        )
    if categorical:
        category_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="<MANQUANT>")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", category_pipeline, categorical))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    classifier = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    model = Pipeline([("preparation", preprocessor), ("gradient_boosting", classifier)])
    model.fit(x_train, y_train)
    validation_scores = model.predict_proba(x_validation)[:, 1]
    top_indices = rank_top_indices(
        validation_scores,
        target_count,
        np.random.default_rng(seed).random(len(validation_scores)),
    )
    captured = int(y_validation[top_indices].sum())
    metrics = {
        "validation_rows": float(len(y_validation)),
        "validation_churned": float(y_validation.sum()),
        "top_target_churned": float(captured),
        "random_expected": float(y_validation.mean() * target_count),
        "roc_auc": float(roc_auc_score(y_validation, validation_scores)),
        "average_precision": float(
            average_precision_score(y_validation, validation_scores)
        ),
        "top_target_rate": float(captured / len(top_indices)),
    }
    scored_validation = pd.DataFrame(
        {
            "index": validation_indices,
            "score": validation_scores,
            "observed_churn": y_validation,
        }
    )
    return model, metrics, scored_validation


def fit_final_c4(
    historical: pd.DataFrame,
    application: pd.DataFrame,
    target_count: int = TARGET_COUNT,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, Pipeline, np.ndarray]:
    """Fit the same gradient-boosting recipe on all 2025 rows and score 2026."""
    target = historical[TARGET_COLUMN].astype("string").eq("1").astype(int).to_numpy()
    x_train = make_model_features(historical, HISTORICAL_DATE)
    x_apply = make_model_features(application, APPLICATION_DATE)
    categorical = list(
        x_train.select_dtypes(include=["object", "string", "category"]).columns
    )
    numerical = list(x_train.select_dtypes(include=["number"]).columns)
    transformers: list[tuple[str, object, list[str]]] = []
    if numerical:
        transformers.append(
            (
                "numerical",
                SimpleImputer(strategy="median", add_indicator=True),
                numerical,
            )
        )
    if categorical:
        category_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="<MANQUANT>")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", category_pipeline, categorical))
    model = Pipeline(
        [
            ("preparation", ColumnTransformer(transformers, remainder="drop")),
            (
                "gradient_boosting",
                HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.06,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=seed,
                ),
            ),
        ]
    )
    model.fit(x_train, target)
    scores = model.predict_proba(x_apply)[:, 1]
    selected = rank_top_indices(
        scores,
        target_count,
        np.random.default_rng(seed).random(len(scores)),
    )
    result = application.iloc[selected][[ID_COLUMN]].reset_index(drop=True)
    return result, model, scores


def export_ids(frame: pd.DataFrame, filename: str) -> bytes:
    """Serialize a single-column target file with Windows line endings."""
    if list(frame.columns) != [ID_COLUMN]:
        raise DataValidationError("Le ciblage à exporter doit contenir uniquement id_client.")
    if len(frame) != TARGET_COUNT or frame[ID_COLUMN].nunique() != TARGET_COUNT:
        raise DataValidationError("Le ciblage doit contenir exactement 2 000 identifiants uniques.")
    if frame[ID_COLUMN].isna().any():
        raise DataValidationError("Le ciblage contient des identifiants manquants.")
    return frame.to_csv(
        index=False, header=False, lineterminator="\r\n", encoding="utf-8"
    ).encode("utf-8")

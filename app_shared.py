"""Shared data loading, calculations, and presentation helpers for the app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from scoring_core import (
    APPLICATION_DATE,
    TARGET_COLUMN,
    DataValidationError,
    evaluate_c2_historical,
    evaluate_profile_rules,
    train_and_evaluate_c4,
    make_profile_features,
    make_multivariate_candidates,
    read_base,
    summarize_bases,
    validate_bases,
)


PROJECT_ROOT = Path(__file__).resolve().parent
HISTORICAL_FILENAME = "base_telecom_2025_12.txt"
APPLICATION_FILENAME = "base_telecom_2026_03.txt"


def _find_default_base(filename: str) -> Path:
    candidates = (
        PROJECT_ROOT / "Ciblage_Aleatoire" / filename,
        PROJECT_ROOT / "Ciblage_profilé" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Fichier introuvable : {filename}. Emplacements recherchés : {expected}"
    )


@st.cache_data(show_spinner="Lecture et vérification des bases…")
def _load_bases(
    historical_upload: bytes | None,
    application_upload: bytes | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if historical_upload is None:
        historical_path = _find_default_base(HISTORICAL_FILENAME)
        historical_upload = historical_path.read_bytes()
        historical_name = historical_path.name
    else:
        historical_name = HISTORICAL_FILENAME

    if application_upload is None:
        application_path = _find_default_base(APPLICATION_FILENAME)
        application_upload = application_path.read_bytes()
        application_name = application_path.name
    else:
        application_name = APPLICATION_FILENAME

    historical = read_base(historical_upload, historical_name)
    application = read_base(application_upload, application_name)
    validate_bases(historical, application)
    return historical, application


@st.cache_data(show_spinner="Préparation des variables de profil…")
def _prepare_profiles(
    historical: pd.DataFrame,
    application: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    return make_profile_features(historical, application)


@st.cache_data(show_spinner="Validation croisée des règles simples…")
def _evaluate_univariate(
    historical_features: pd.DataFrame,
    target: Any,
    candidates: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds, summary, _ = evaluate_profile_rules(
        historical_features,
        target,
        candidates,
    )
    return folds, summary


@st.cache_data(show_spinner="Comparaison des profils simples et combinés…")
def _evaluate_comparison(
    historical_features: pd.DataFrame,
    target: Any,
    candidates: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    multivariate_candidates = make_multivariate_candidates(candidates)
    all_candidates = dict(candidates)
    all_candidates.update(multivariate_candidates)
    comparison_folds, comparison_summary, _ = evaluate_profile_rules(
        historical_features,
        target,
        all_candidates,
    )
    univariate_folds = comparison_folds.loc[
        comparison_folds["nombre_variables"].eq(1)
    ].copy()
    univariate_summary = comparison_summary.loc[
        comparison_summary["nombre_variables"].eq(1)
    ].copy()
    return (
        univariate_folds,
        univariate_summary,
        comparison_folds.assign(
            type=lambda frame: frame["règle"].map(
                lambda rule: "Multivarié"
                if rule in multivariate_candidates
                else "Univarié"
            )
        ),
    )


def get_project_data() -> dict[str, Any]:
    try:
        historical, application = _load_bases(
            st.session_state.get("historical_upload_bytes"),
            st.session_state.get("application_upload_bytes"),
        )
        historical_features, application_features, candidates = _prepare_profiles(
            historical, application
        )
    except FileNotFoundError:
        st.info(
            "Aucune base locale n’est disponible. Téléversez les bases 2025 et "
            "2026 dans la barre latérale pour commencer."
        )
        st.stop()
    except DataValidationError as exc:
        st.error(f"Les bases ne peuvent pas être utilisées : {exc}")
        st.stop()

    target = historical[TARGET_COLUMN].astype("string").eq("1").astype(int).to_numpy()
    return {
        "historical": historical,
        "application": application,
        "historical_features": historical_features,
        "application_features": application_features,
        "candidates": candidates,
        "target": target,
        "summary": summarize_bases(historical, application),
        "application_date": APPLICATION_DATE,
    }


def run_univariate_comparison(
    context: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _evaluate_univariate(
        context["historical_features"],
        context["target"],
        context["candidates"],
    )


def run_full_comparison(
    context: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return _evaluate_comparison(
        context["historical_features"],
        context["target"],
        context["candidates"],
    )


@st.cache_data(show_spinner="Évaluation de la règle métier sur l’historique…")
def evaluate_business_rule(historical: pd.DataFrame) -> dict[str, float]:
    return evaluate_c2_historical(historical)


@st.cache_data(show_spinner="Entraînement et validation du modèle C4…")
def evaluate_model(historical: pd.DataFrame) -> dict[str, float]:
    _, metrics, _ = train_and_evaluate_c4(historical)
    return metrics


def format_rule_summary(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.copy()
    result = result.rename(
        columns={
            "règle": "Critère",
            "nombre_variables": "Nombre de variables",
            "moyenne_resilies": "Résiliés moyens / 2 000",
            "ecart_type": "Écart-type",
            "minimum": "Minimum",
            "maximum": "Maximum",
            "taux_moyen": "Taux moyen ciblé",
        }
    )
    if "Taux moyen ciblé" in result:
        result["Taux moyen ciblé"] = (
            100 * result["Taux moyen ciblé"]
        ).round(1)
    for column in ("Résiliés moyens / 2 000", "Écart-type"):
        if column in result:
            result[column] = result[column].round(1)
    return result

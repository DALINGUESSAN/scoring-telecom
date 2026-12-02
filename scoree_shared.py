"""Shared input loading and session helpers for the notebook-based app."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from scoree_core import analyze_bases, read_base, validate_bases


PROJECT_ROOT = Path(__file__).resolve().parent
HISTORICAL_FILENAME = "base_telecom_2025_12.txt"
APPLICATION_FILENAME = "base_telecom_2026_03.txt"


def _default_file(filename: str) -> Path | None:
    for folder in ("data", "Ciblage_Aleatoire", "Ciblage_profilé"):
        candidate = PROJECT_ROOT / folder / filename
        if candidate.is_file():
            return candidate
    return None


def get_input_bytes() -> tuple[bytes | None, bytes | None]:
    sources: list[bytes | None] = []
    for key, filename in (
        ("historical_upload_bytes", HISTORICAL_FILENAME),
        ("application_upload_bytes", APPLICATION_FILENAME),
    ):
        content = st.session_state.get(key)
        if content is None:
            path = _default_file(filename)
            content = path.read_bytes() if path is not None else None
        sources.append(content)
    return sources[0], sources[1]


@st.cache_data(show_spinner=False, ttl=3600, max_entries=2)
def load_source_bases(
    historical_bytes: bytes, application_bytes: bytes
) -> tuple[pd.DataFrame, pd.DataFrame]:
    historical = read_base(historical_bytes, HISTORICAL_FILENAME)
    application = read_base(application_bytes, APPLICATION_FILENAME)
    validate_bases(historical, application)
    return historical, application


@st.cache_data(show_spinner=False, ttl=3600, max_entries=2)
def run_notebook_analysis(
    historical_bytes: bytes, application_bytes: bytes
) -> dict[str, Any]:
    historical = read_base(historical_bytes, HISTORICAL_FILENAME)
    application = read_base(application_bytes, APPLICATION_FILENAME)
    return analyze_bases(historical, application)


def require_analysis() -> dict[str, Any]:
    analysis = st.session_state.get("scoree_analysis")
    if (
        analysis is None
        or st.session_state.get("scoree_analysis_fingerprint")
        != st.session_state.get("input_fingerprint")
    ):
        st.info(
            "Chargez les deux bases dans la barre latérale, puis lancez "
            "l’analyse depuis **Tableau de bord**."
        )
        st.stop()
    return analysis


def fingerprint_inputs(
    historical_bytes: bytes | None, application_bytes: bytes | None
) -> str:
    return hashlib.sha256(
        (historical_bytes or b"base-historique-locale-absente")
        + b"\0"
        + (application_bytes or b"base-application-locale-absente")
    ).hexdigest()

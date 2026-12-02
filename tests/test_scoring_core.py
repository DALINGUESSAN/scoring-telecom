import numpy as np
import pandas as pd
import pytest

from scoring_core import (
    ID_COLUMN,
    TARGET_COLUMN,
    DataValidationError,
    categorical_profile,
    evaluate_profile_rules,
    export_ids,
    numeric_profile,
    quantile_classify,
    read_base,
    validate_bases,
)


def test_read_base_preserves_ids_and_decodes_windows_text():
    content = (
        "id_client;csp;date_naissance\n"
        "ID_001;Profession libérale;23/09/1998\n"
    ).encode("cp1252")

    frame = read_base(content, "base.txt")

    assert frame.loc[0, ID_COLUMN] == "ID_001"
    assert frame.loc[0, "csp"] == "Profession libérale"
    assert frame.loc[0, "date_naissance"] == pd.Timestamp("1998-09-23")


def test_validate_bases_rejects_target_in_application():
    historical = pd.DataFrame(
        {"id_client": ["ID_1", "ID_2"], "flag_resiliation": ["0", "1"], "x": [1, 2]}
    )
    application = pd.DataFrame(
        {"id_client": ["ID_3"], "flag_resiliation": ["0"], "x": [3]}
    )

    with pytest.raises(DataValidationError, match="ne doit pas contenir"):
        validate_bases(historical, application)


def test_quantile_classes_use_historical_cut_points():
    reference = pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    application = pd.Series([-10, 4.5, 20])

    reference_class, application_class = quantile_classify(
        reference, application, class_count=5
    )

    assert reference_class.notna().all()
    assert application_class.notna().all()
    assert application_class.iloc[0] == reference_class.min()
    assert application_class.iloc[-1] == reference_class.max()


def test_cross_validation_scores_each_rule_on_fixed_target_size():
    rows = 2_500
    target = np.tile([0, 1], rows // 2)
    frame = pd.DataFrame(
        {"segment": np.where(target == 1, "A", "B"), "other": np.arange(rows) % 4}
    )

    folds, summary, assignments = evaluate_profile_rules(
        frame,
        target,
        {"Segment": ["segment"], "Combination": ["segment", "other"]},
        target_count=50,
    )

    assert len(assignments) == rows
    assert folds.groupby("règle")["résiliés_dans_2000"].size().eq(5).all()
    assert summary["moyenne_resilies"].between(0, 50).all()


def test_categorical_profile_reports_risk_and_association_measures():
    frame = pd.DataFrame(
        {
            "segment": ["A"] * 4 + ["B"] * 6,
            "flag_resiliation": ["1", "1", "0", "0", "1", "0", "0", "0", "0", "0"],
        }
    )

    table, measures = categorical_profile(frame, "segment")

    assert table.loc["A", "taux_résiliation"] == 0.5
    assert table.loc["A", "woe_risque"] > 0
    assert measures["cramers_v"] > 0
    assert measures["information_value"] >= 0


def test_numeric_profile_returns_group_summary_and_effect_sizes():
    frame = pd.DataFrame(
        {
            "flag_resiliation": ["0"] * 20 + ["1"] * 20,
            "volume": list(range(20)) + list(range(30, 50)),
        }
    )

    table, measures = numeric_profile(frame, "volume")

    assert set(table.index) == {"Actifs (0)", "Résiliés (1)"}
    assert table.loc["Résiliés (1)", "moyenne"] > table.loc["Actifs (0)", "moyenne"]
    assert table["IC95_inf"].notna().all()
    assert measures["cohens_d"] > 0
    assert measures["eta_squared"] > 0


def test_export_has_exactly_2000_ids_and_windows_line_endings():
    frame = pd.DataFrame({ID_COLUMN: [f"ID_{index:04}" for index in range(2_000)]})

    content = export_ids(frame, "c3.txt")

    assert content.count(b"\r\n") == 2_000
    assert content.count(b"\n") == 2_000
    assert content.splitlines()[0] == b"ID_0000"
    assert len(content.splitlines()) == 2_000
    assert not content.startswith(b"id_client")


def test_export_rejects_duplicate_ids():
    frame = pd.DataFrame({ID_COLUMN: ["ID_1"] * 2_000})

    with pytest.raises(DataValidationError, match="2 000 identifiants uniques"):
        export_ids(frame, "c3.txt")

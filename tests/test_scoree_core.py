import numpy as np
import pandas as pd

from scoree_core import (
    encode_woe,
    population_stability_index,
    read_base,
    table_deciles,
)


def test_read_base_preserves_utf8_accents():
    content = "id_client;csp\n1;Profession libérale\n".encode("utf-8")

    frame = read_base(content, "utf8.txt")

    assert frame.loc[0, "csp"] == "Profession libérale"


def test_read_base_accepts_windows_1252_files():
    content = "id_client;csp\n1;Profession libérale\n".encode("cp1252")

    frame = read_base(content, "legacy.txt")

    assert frame.loc[0, "csp"] == "Profession libérale"


def test_encode_woe_handles_categorical_inputs_and_unseen_values():
    training = pd.Series(
        pd.Categorical(["A", "A", "B", "B"], categories=["A", "B", "C"])
    )
    target = pd.Series([1, 1, 0, 0])
    other = pd.Series(pd.Categorical(["A", "C"], categories=["A", "B", "C"]))

    training_encoded, other_encoded, _ = encode_woe(training, target, other)

    assert training_encoded.notna().all()
    assert other_encoded.iloc[0] != 0
    assert other_encoded.iloc[1] == 0


def test_deciles_put_highest_scores_in_first_decile():
    scores = np.linspace(0.01, 1.0, 100)
    target = pd.Series((scores >= 0.9).astype(int))

    deciles = table_deciles(target, scores)

    assert deciles.iloc[0]["decile"] == 1
    assert deciles.iloc[0]["taux_resiliation"] == 1.0
    assert deciles.iloc[-1]["decile"] == 10


def test_population_stability_index_is_zero_for_identical_scores():
    scores = np.linspace(0.01, 0.99, 500)

    assert population_stability_index(scores, scores) == 0.0


def test_population_stability_index_detects_distribution_shift():
    reference = np.linspace(0.01, 0.45, 500)
    current = np.linspace(0.55, 0.99, 500)

    assert population_stability_index(reference, current) > 0.25

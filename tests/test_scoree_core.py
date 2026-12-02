import numpy as np
import pandas as pd

from scoree_core import population_stability_index, table_deciles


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

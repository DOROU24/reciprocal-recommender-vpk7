from dataclasses import replace

import pytest

from app.initialization import (
    CONSTANT,
    GLOBAL_MEAN,
    WEIGHTED_NEIGHBORS,
    InitializationConfig,
    Observations,
    similarity,
)


def test_fully_known_values_including_zero_are_preserved_by_all_strategies():
    target = Observations(1, (0.8,), (0.0,), (0.0,))
    donor = Observations(2, (0.8,), (0.8,), (1.0,))
    for strategy in (CONSTANT, GLOBAL_MEAN, WEIGHTED_NEIGHBORS):
        result = strategy.initialize(target, [donor], InitializationConfig())
        assert result.preferences.values == result.weights.values == (0.0,)
        assert result.preferences.sources == result.weights.sources == ("explicit",)
        assert result.donors_considered == 0


def test_overlap_renormalization_and_worked_example():
    target = Observations(1, (0.8, 0.4), (0.9, None), (None, None))
    a = Observations(2, (0.6, 0.4), (0.5, 0.2), (None, None))
    b = Observations(3, (0.8, 0.6), (0.9, 0.8), (None, None))
    config = InitializationConfig(min_neighbors=2)
    match = similarity(target, a, config)
    assert match.raw == pytest.approx(0.75)
    assert match.overlap == 3
    assert match.effective == pytest.approx(0.375)
    result = WEIGHTED_NEIGHBORS.initialize(target, [a, b], config)
    estimate = result.preferences.coordinates[1]
    assert estimate.value == pytest.approx((0.375 * 0.2 + 0.475 * 0.8) / 0.85)
    assert estimate.source == "neighbors"
    assert estimate.observed_donors == estimate.selected_neighbors == 2
    assert result.weights.values == (1.0, 1.0)
    assert result.weights.sources == ("default", "default")
    assert result.positive_similarity_donors == result.donors_considered == 2


def test_coefficients_and_counts_only_use_enabled_components():
    target = Observations(1, (0.0, 0.0), (0.0, None), (0.0, 0.0))
    donor = Observations(2, (1.0, 1.0), (0.5, 1.0), (0.2, 0.2))
    config = InitializationConfig(alpha=0.1, beta=0.2, delta=0.7, tau=0)
    match = similarity(target, donor, config)
    assert match.overlap == 5
    assert match.raw == match.effective == pytest.approx(0.66)
    match = similarity(target, donor, replace(config, alpha=0, beta=0.25, delta=0.75, tau=3))
    assert match.overlap == 3
    assert match.raw == pytest.approx(0.725)
    assert match.effective == pytest.approx(0.3625)


def test_gamma_and_tau_change_relative_contributions():
    target = Observations(1, (0.0, 0.0), (0.0, None), (None, None))
    close = Observations(2, (0.0, 0.0), (None, 1.0), (None, None))
    far = Observations(3, (0.4, 0.4), (0.0, 0.0), (None, None))
    config = InitializationConfig(alpha=0.5, beta=0.5, delta=0, tau=0, min_neighbors=2)

    def estimate(conf):
        return WEIGHTED_NEIGHBORS.initialize(target, [close, far], conf).preferences.values[1]

    assert estimate(config) == pytest.approx(1 / 1.8)
    assert estimate(replace(config, gamma=2)) == pytest.approx(1 / 1.64)
    assert estimate(replace(config, tau=3)) == pytest.approx(0.4 / 0.8)
    assert estimate(replace(config, gamma=1e300)) == 1


@pytest.mark.parametrize("with_overlap", [True, False])
def test_unavailable_or_zero_similarity_falls_back_to_global_average(with_overlap):
    target = Observations(1, (0.0,), (None,), (None,))
    donor = Observations(2, (1.0,), (0.8,), (0.0,))
    coefficients = (1, 0, 0) if with_overlap else (0, 1, 0)
    config = InitializationConfig(*coefficients, min_neighbors=1)
    match = similarity(target, donor, config)
    assert (match.effective if match else None) == (0.0 if with_overlap else None)
    result = WEIGHTED_NEIGHBORS.initialize(target, [donor], config)
    assert result.preferences.values == (0.8,)
    assert result.weights.values == (0.0,)
    assert result.preferences.sources == result.weights.sources == ("global_mean",)
    assert result.positive_similarity_donors == 0


def test_minimum_count_empty_donors_and_strategy_fallbacks():
    target = Observations(1, (0.0,), (None,), (None,))
    donors = [Observations(2, (0.0,), (0.8,), (None,)), Observations(3, (0.5,), (0.4,), (None,))]
    conf = InitializationConfig()
    for strategy in (WEIGHTED_NEIGHBORS, GLOBAL_MEAN):
        result = strategy.initialize(target, donors, conf)
        assert result.preferences.values == pytest.approx((0.6,))
        assert result.preferences.sources == ("global_mean",)
        assert result.weights.sources == ("default",)
    for strategy, pool in ((WEIGHTED_NEIGHBORS, []), (CONSTANT, donors)):
        result = strategy.initialize(target, pool, conf)
        assert result.preferences.values == (0.5,)
        assert result.weights.values == (1.0,)
        assert result.preferences.sources == result.weights.sources == ("default",)


def test_coordinate_specific_top_k_self_exclusion_and_order_independence():
    target = Observations(1, (0.0, 0.0), (None, None), (None, None))
    donors = [
        Observations(1, (0.0, 0.0), (0.9, 0.9), (0.9, 0.9)),
        Observations(2, (0.0, 0.0), (0.2, None), (None, 0.3)),
        Observations(3, (0.0, 0.0), (0.8, 0.7), (0.4, 0.8)),
        Observations(4, (1.0, 1.0), (0.7, 0.6), (0.5, 0.9)),
    ]
    config = InitializationConfig(min_neighbors=1, top_k=1)
    result = WEIGHTED_NEIGHBORS.initialize(target, donors, config)
    assert result.donors_considered == 3
    assert result.preferences.values == (0.2, 0.7)
    assert result.weights.values == (0.4, 0.3)
    assert WEIGHTED_NEIGHBORS.initialize(target, reversed(donors), config) == result

    def reverse_features(row):
        return Observations(row.id, *(vector[::-1] for vector in row.vectors))

    reversed_result = WEIGHTED_NEIGHBORS.initialize(
        reverse_features(target), map(reverse_features, donors), config
    )
    assert reversed_result.preferences.coordinates == result.preferences.coordinates[::-1]
    assert reversed_result.weights.coordinates == result.weights.coordinates[::-1]
    all_neighbors = WEIGHTED_NEIGHBORS.initialize(target, donors, replace(config, top_k=None))
    assert all_neighbors.preferences.values == (0.5, 0.7)
    assert all(0 <= v <= 1 for v in all_neighbors.preferences.values + all_neighbors.weights.values)


@pytest.mark.parametrize(
    "values",
    [
        {"alpha": -0.1},
        {"alpha": 0.2},
        {"beta": True},
        {"delta": float("nan")},
        {"gamma": 0},
        {"gamma": float("inf")},
        {"tau": -1},
        {"tau": "3"},
        {"top_k": 2},
        {"top_k": 4.0},
        {"min_neighbors": 0},
    ],
)
def test_invalid_config(values):
    with pytest.raises(ValueError):
        InitializationConfig(**values)


@pytest.mark.parametrize(
    "x,p,w", [((None,), (0.1,), (0.2,)), ((0,), (), (0,)), ((0,), (1.1,), (0,))]
)
def test_invalid_observations(x, p, w):
    with pytest.raises(ValueError):
        Observations(None, x, p, w)

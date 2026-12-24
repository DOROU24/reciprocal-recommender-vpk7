import pytest

from app.ranking import (
    Profile,
    ReciprocalBaseline,
    ReciprocalWeighted,
    Scores,
    compatibility,
    weighted_compatibility,
)
from app.seed import dataset, generated_weights


def test_asymmetric_directions_and_geometric_mean():
    a = Profile((0, 0.5), (1, 0.5))
    b = Profile((0.5, 0.5), (0.5, 1))
    ranker = ReciprocalBaseline()
    expected = pytest.approx(0.6123724356957945)
    assert ranker.compare(a, b) == Scores(0.75, 0.5, expected)
    assert ranker.compare(b, a) == Scores(0.5, 0.75, expected)


@pytest.mark.parametrize(("value", "expected"), [(0, 1), (0.25, 0.75), (1, 0)])
def test_equal_directional_scores(value, expected):
    user = Profile((0,), (0,))
    candidate = Profile((value,), (value,))
    assert ReciprocalBaseline().compare(user, candidate) == Scores(expected, expected, expected)


def test_one_zero_direction_yields_zero():
    a = Profile((0,), (1,))
    b = Profile((0,), (0,))
    ranker = ReciprocalBaseline()
    assert ranker.compare(a, b) == Scores(0, 1, 0)
    assert ranker.compare(b, a) == Scores(1, 0, 0)


def test_dataset_reproduction():
    names = ("a", "b")
    assert dataset(names, 5, 42) == dataset(names, 5, 42)
    assert dataset(names, 5, 43) != dataset(names, 5, 42)


@pytest.mark.parametrize(
    ("preferences", "traits"),
    [
        ((0.5,), (0.25, 0.5)),
        ((0.25, 0.5), (0.5,)),
        ((), ()),
        (((0.5,),), (0.5,)),
    ],
)
def test_compatibility_rejects_invalid_vectors(preferences, traits):
    with pytest.raises(ValueError):
        compatibility(preferences, traits)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), -0.01, 1.01, "0.5", True]
)
def test_compatibility_rejects_invalid_values_in_both_arguments(value):
    with pytest.raises(ValueError):
        compatibility((value,), (0.5,))
    with pytest.raises(ValueError):
        compatibility((0.5,), (value,))


@pytest.mark.parametrize("weight", [1.0, 0.3, 5e-324])
def test_uniform_positive_weights_match_the_baseline_exactly(weight):
    wanted = (0.1, 0.6, 0.4)
    traits = (0.8, 0.3, 0.2)
    assert weighted_compatibility(wanted, traits, (weight,) * 3) == compatibility(wanted, traits)


def test_zero_weights_and_perfect_match():
    wanted = (0.0, 0.5)
    assert weighted_compatibility(wanted, (1.0, 0.75), (0.0, 1.0)) == 0.75
    assert weighted_compatibility(wanted, (0.0, 0.75), (0.0, 1.0)) == 0.75
    assert weighted_compatibility(wanted, (1.0, 0.0), (0.0, 0.0)) == 1.0
    assert weighted_compatibility(wanted, wanted, (0.7, 0.8)) == 1.0
    assert weighted_compatibility((0.0, 0.0), (1.0, 1.0), (0.7, 0.8)) == 0.0


def test_penalty_scaling_and_feature_order():
    wanted = (0.0, 0.0, 0.5)
    traits = (1.0, 0.0, 0.75)
    weights = (0.5, 0.25, 0.125)
    score = weighted_compatibility(wanted, traits, weights)
    assert 0.0 < score < weighted_compatibility(wanted, traits, (0.125, 0.5, 0.25)) < 1.0
    assert weighted_compatibility(wanted, traits, (1.0, 0.5, 0.25)) == pytest.approx(score)
    assert weighted_compatibility(wanted[::-1], traits[::-1], weights[::-1]) == pytest.approx(score)


def test_weights_for_both_directions_are_independent():
    a = Profile((0.25, 1.0), (0.0, 0.0), (1.0, 0.0))
    b = Profile((0.5, 1.0), (0.0, 0.25), (0.0, 1.0))
    ranker = ReciprocalWeighted()
    assert ranker.compare(a, b) == Scores(0.5, 0.25, pytest.approx(0.3535533905932738))
    assert ranker.compare(b, a) == Scores(0.25, 0.5, pytest.approx(0.3535533905932738))
    baseline = ReciprocalBaseline()
    assert baseline.compare(a, b) == baseline.compare(
        Profile(a.characteristics, a.preferences), Profile(b.characteristics, b.preferences)
    )
    with pytest.raises(ValueError):
        ranker.compare(a, Profile(b.characteristics, b.preferences))


def test_weighted_ranker_requires_one_shared_dimension_across_profiles():
    a = Profile((0.0,), (0.0, 1.0), (0.5, 0.5))
    b = Profile((0.0, 0.0), (0.5,), (0.5,))
    with pytest.raises(ValueError, match="equal lengths"):
        ReciprocalWeighted().compare(a, b)


@pytest.mark.parametrize(
    "weights",
    [
        (),
        (1.0,),
        (1.0, 1.0, 1.0),
        (1.0, float("nan")),
        (1.0, float("inf")),
        (-0.1, 1.0),
        (1.1, 1.0),
        ("0.1", 1.0),
        (True, 1.0),
        (None, 1.0),
        ((1.0,), 1.0),
    ],
)
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        weighted_compatibility((0.5, 0.5), (0.5, 0.5), weights)


def test_random_weight_stream_is_reproducible():
    names = ("a", "b")
    weights = generated_weights(names, 4, 42)
    assert weights == generated_weights(names, 4, 42)
    assert weights != generated_weights(names, 4, 43)
    assert weights[0] != weights[1]

from dataclasses import dataclass
from math import fsum, sqrt
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Profile:
    characteristics: tuple[float, ...]
    preferences: tuple[float, ...]
    weights: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Scores:
    forward_score: float
    reverse_score: float
    score: float


class Algorithm(Protocol):
    name: str

    def compare(self, user: Profile, candidate: Profile) -> Scores: ...


def _validate_vectors(*vectors: tuple[float, ...]) -> None:
    if not all(isinstance(vector, tuple) for vector in vectors):
        raise ValueError("Compatibility vectors must be tuples")
    size = len(vectors[0])
    if not size or any(len(vector) != size for vector in vectors):
        raise ValueError("Compatibility vectors must be nonempty and have equal lengths")
    if any(
        type(value) not in (int, float) or not (0 <= value <= 1)
        for vector in vectors
        for value in vector
    ):
        raise ValueError("Compatibility values must be finite numbers in [0, 1]")


def compatibility(preferences: tuple[float, ...], traits: tuple[float, ...]) -> float:
    """Score equal-length nonempty tuples of finite int/float values in [0, 1]."""
    _validate_vectors(preferences, traits)
    return _unweighted_score(preferences, traits)


def _unweighted_score(preferences: tuple[float, ...], traits: tuple[float, ...]) -> float:
    return 1.0 - float(np.mean(np.abs(np.subtract(preferences, traits))))


def weighted_compatibility(
    preferences: tuple[float, ...], traits: tuple[float, ...], weights: tuple[float, ...]
) -> float:
    """Score a candidate using the requester's weights in the shared feature order."""
    _validate_vectors(preferences, traits, weights)
    return _weighted_score(preferences, traits, weights)


def _weighted_score(
    preferences: tuple[float, ...], traits: tuple[float, ...], weights: tuple[float, ...]
) -> float:
    largest = max(weights)
    if largest == 0:
        return 1.0
    if largest == min(weights):
        return _unweighted_score(preferences, traits)
    # Relative weights keep products representable even when every weight is tiny.
    relative = tuple(weight / largest for weight in weights)
    penalty = fsum(
        weight * abs(wanted - actual)
        for wanted, actual, weight in zip(preferences, traits, relative, strict=True)
    )
    return 1.0 - penalty / fsum(relative)


class ReciprocalBaseline:
    name = "reciprocal_baseline_v1"

    def compare(self, user: Profile, candidate: Profile) -> Scores:
        forward = compatibility(user.preferences, candidate.characteristics)
        reverse = compatibility(candidate.preferences, user.characteristics)
        return Scores(forward, reverse, sqrt(forward * reverse))


class ReciprocalWeighted:
    name = "reciprocal_weighted_v1"

    def compare(self, user: Profile, candidate: Profile) -> Scores:
        if user.weights is None or candidate.weights is None:
            raise ValueError("Weighted compatibility requires weights for both users")
        _validate_vectors(
            user.characteristics,
            user.preferences,
            user.weights,
            candidate.characteristics,
            candidate.preferences,
            candidate.weights,
        )
        forward = _weighted_score(user.preferences, candidate.characteristics, user.weights)
        reverse = _weighted_score(candidate.preferences, user.characteristics, candidate.weights)
        return Scores(forward, reverse, sqrt(forward * reverse))

"""Statistical initialization from original observations in a shared feature order."""

from dataclasses import dataclass
from math import fsum, isclose
from sys import float_info
from typing import Iterable, Literal, Protocol

PartialVector = tuple[float | None, ...]
CoordinateSource = Literal["explicit", "neighbors", "global_mean", "default", "migrated"]
StrategyName = Literal[
    "constant_initializer_v1", "global_mean_initializer_v1", "weighted_neighbors_initializer_v1"
]


@dataclass(frozen=True)
class InitializationConfig:
    alpha: float = 1 / 3
    beta: float = 1 / 3
    delta: float = 1 / 3
    gamma: float = 1.0
    tau: float = 3.0
    top_k: int | None = 20
    min_neighbors: int = 3

    @property
    def coefficients(self) -> tuple[float, float, float]:
        return self.alpha, self.beta, self.delta

    def __post_init__(self):
        if not all(type(v) in (float, int) and 0 <= v <= 1 for v in self.coefficients):
            raise ValueError("Similarity coefficients must be finite numbers in [0, 1]")
        if not isclose(fsum(self.coefficients), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Similarity coefficients must sum to 1")
        for value, name in ((self.gamma, "gamma"), (self.tau, "tau")):
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.gamma == 0:
            raise ValueError("gamma must be positive")
        if type(self.min_neighbors) is not int or self.min_neighbors < 1:
            raise ValueError("min_neighbors must be a positive integer")
        if self.top_k is not None and (
            type(self.top_k) is not int or self.top_k < self.min_neighbors
        ):
            raise ValueError("top_k must be None or an integer at least min_neighbors")


@dataclass(frozen=True)
class Observations:
    """Only original X and trustworthy P/W, with unavailable observations set to None."""

    id: int | None
    characteristics: tuple[float, ...]
    preferences: PartialVector
    weights: PartialVector

    @property
    def vectors(self) -> tuple[PartialVector, PartialVector, PartialVector]:
        return self.characteristics, self.preferences, self.weights

    def __post_init__(self):
        size = len(self.characteristics)
        if not size or any(len(vector) != size for vector in self.vectors):
            raise ValueError("Initialization vectors must be nonempty and have equal lengths")
        if any(value is None for value in self.characteristics) or any(
            type(value) not in (int, float) or not 0 <= value <= 1
            for vector in self.vectors
            for value in vector
            if value is not None
        ):
            raise ValueError("Initialization uses numbers in [0, 1] and allows gaps only in P/W")


@dataclass(frozen=True)
class Similarity:
    raw: float
    effective: float
    overlap: int


def similarity(
    target: Observations, donor: Observations, config: InitializationConfig
) -> Similarity | None:
    components = []
    overlap = 0
    for left, right, coefficient in zip(
        target.vectors, donor.vectors, config.coefficients, strict=True
    ):
        if coefficient == 0:
            continue
        differences = [
            abs(a - b) for a, b in zip(left, right, strict=True) if a is not None and b is not None
        ]
        if differences:
            count = len(differences)
            components.append((coefficient, 1 - fsum(differences) / count))
            overlap += count
    if not overlap:
        return None
    total = fsum(coefficient for coefficient, _ in components)
    raw = fsum((coefficient / total) * score for coefficient, score in components)
    return Similarity(raw, raw * (overlap / (overlap + config.tau)), overlap)


@dataclass(frozen=True)
class CoordinateEstimate:
    value: float
    source: CoordinateSource
    observed_donors: int = 0
    selected_neighbors: int = 0


@dataclass(frozen=True)
class InitializedVector:
    coordinates: tuple[CoordinateEstimate, ...]

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(item.value for item in self.coordinates)

    @property
    def sources(self) -> tuple[CoordinateSource, ...]:
        return tuple(item.source for item in self.coordinates)


@dataclass(frozen=True)
class InitializationResult:
    algorithm: str
    preferences: InitializedVector
    weights: InitializedVector
    donors_considered: int
    positive_similarity_donors: int


class PreferenceInitializer(Protocol):
    def initialize(
        self, target: Observations, donors: Iterable[Observations], config: InitializationConfig
    ) -> InitializationResult: ...


@dataclass(frozen=True)
class StatisticalInitializer:
    name: StrategyName

    def __post_init__(self):
        if self.name not in (
            "constant_initializer_v1",
            "global_mean_initializer_v1",
            "weighted_neighbors_initializer_v1",
        ):
            raise ValueError("Unknown initialization strategy")

    def initialize(
        self, target: Observations, donors: Iterable[Observations], config: InitializationConfig
    ) -> InitializationResult:
        pool: dict[int, Observations] = {}
        if self.name != "constant_initializer_v1" and None in target.preferences + target.weights:
            for donor in donors:
                if donor.id is None:
                    raise ValueError("Donors require stable identifiers")
                if donor.id == target.id:
                    continue
                if donor.id in pool:
                    raise ValueError("Donor identifiers must be unique")
                if len(donor.characteristics) != len(target.characteristics):
                    raise ValueError("Target and donors must use the same feature order and size")
                pool[donor.id] = donor

        similarities: dict[int, float] = {}
        if self.name == "weighted_neighbors_initializer_v1":
            for uid, donor in pool.items():
                match = similarity(target, donor, config)
                if match is not None and match.effective > 0:
                    similarities[uid] = match.effective
        by_similarity = sorted(similarities, key=lambda uid: (-similarities[uid], uid))
        preferences = self._fill(
            target.preferences,
            0.5,
            {uid: donor.preferences for uid, donor in pool.items()},
            similarities,
            by_similarity,
            config,
        )
        weights = self._fill(
            target.weights,
            1.0,
            {uid: donor.weights for uid, donor in pool.items()},
            similarities,
            by_similarity,
            config,
        )
        return InitializationResult(self.name, preferences, weights, len(pool), len(similarities))

    @staticmethod
    def _fill(
        vector: PartialVector,
        default: float,
        observations: dict[int, PartialVector],
        similarities: dict[int, float],
        by_similarity: list[int],
        config: InitializationConfig,
    ) -> InitializedVector:
        estimates = []
        for index, value in enumerate(vector):
            if value is not None:
                estimates.append(CoordinateEstimate(value, "explicit"))
                continue
            known = {
                uid: values[index]
                for uid, values in observations.items()
                if values[index] is not None
            }
            selected = [uid for uid in by_similarity if uid in known][: config.top_k]
            count = len(selected)
            if count >= config.min_neighbors:
                # Common scaling cancels in the mean and keeps the largest weight at 1.
                largest = similarities[selected[0]]
                weights = [(similarities[uid] / largest) ** config.gamma for uid in selected]
                estimate = fsum(
                    weight * known[uid] for uid, weight in zip(selected, weights, strict=True)
                ) / fsum(weights)
                estimates.append(CoordinateEstimate(estimate, "neighbors", len(known), count))
            elif known:
                estimate = fsum(known[uid] for uid in sorted(known)) / len(known)
                estimates.append(CoordinateEstimate(estimate, "global_mean", len(known), count))
            else:
                estimates.append(CoordinateEstimate(default, "default"))
        return InitializedVector(tuple(estimates))


CONSTANT = StatisticalInitializer("constant_initializer_v1")
GLOBAL_MEAN = StatisticalInitializer("global_mean_initializer_v1")
WEIGHTED_NEIGHBORS = StatisticalInitializer("weighted_neighbors_initializer_v1")

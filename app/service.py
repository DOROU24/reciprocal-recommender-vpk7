from dataclasses import asdict

from .db import InitializationRecord, Repository, StoredUser
from .features import valid_vector
from .initialization import CONSTANT, InitializationConfig, Observations, PreferenceInitializer
from .ranking import Algorithm, Profile


class UnknownUser(Exception):
    pass


class IncompleteProfile(Exception):
    pass


def _observed(values, sources, accepted_sources, names):
    values = values if isinstance(values, dict) else {}
    sources = sources if isinstance(sources, dict) else {}
    observations = []
    for key in names:
        value = values.get(key)
        if sources.get(key) not in accepted_sources or type(value) not in (int, float):
            value = None
        observations.append(value if value is not None and 0 <= value <= 1 else None)
    return tuple(observations)


def _donors(repo: Repository, names: tuple[str, ...]):
    for row in repo.profiles():
        if valid_vector(row.characteristics, names):
            yield Observations(
                row.id,
                tuple(row.characteristics[key] for key in names),
                _observed(
                    row.input_preferences, row.preference_sources, ("explicit", "migrated"), names
                ),
                _observed(row.input_weights, row.weight_sources, ("explicit",), names),
            )


def register(
    repo: Repository,
    names: tuple[str, ...],
    target: Observations,
    initializer: PreferenceInitializer,
    config: InitializationConfig,
    *,
    omitted_weights: bool,
) -> StoredUser:
    legacy_default = omitted_weights and None not in target.preferences
    strategy = CONSTANT if legacy_default else initializer
    result = strategy.initialize(target, _donors(repo, names), config)
    if legacy_default:
        weights_source = "default"
    elif None not in target.weights:
        weights_source = "explicit"
    else:
        weights_source = "initialized"
    return repo.add(
        dict(zip(names, target.characteristics, strict=True)),
        dict(zip(names, result.preferences.values, strict=True)),
        dict(zip(names, result.weights.values, strict=True)),
        initialization=InitializationRecord(
            dict(zip(names, target.preferences, strict=True)),
            dict(zip(names, target.weights, strict=True)),
            dict(zip(names, result.preferences.sources, strict=True)),
            dict(zip(names, result.weights.sources, strict=True)),
            result.algorithm,
        ),
        weights_source=weights_source,
    )


def complete(user: StoredUser, names: tuple[str, ...]) -> bool:
    return all(
        valid_vector(values, names)
        for values in (
            user.characteristics,
            user.initial_preferences,
            user.adaptive_preferences,
            user.initial_weights,
            user.adaptive_weights,
        )
    )


def require_user(rows: list[StoredUser], uid: int, names: tuple[str, ...]) -> StoredUser:
    user = next((row for row in rows if row.id == uid), None)
    if user is None:
        raise UnknownUser
    if not complete(user, names):
        raise IncompleteProfile
    return user


def profile(user: StoredUser, names: tuple[str, ...]) -> Profile:
    return Profile(
        tuple(user.characteristics[key] for key in names),
        tuple(user.adaptive_preferences[key] for key in names),
        tuple(user.adaptive_weights[key] for key in names),
    )


def recommend(repo: Repository, uid: int, limit: int, names: tuple[str, ...], algorithm: Algorithm):
    return rank(repo.profiles(), uid, limit, names, algorithm)


def rank(
    rows: list[StoredUser], uid: int, limit: int, names: tuple[str, ...], algorithm: Algorithm
):
    source = profile(require_user(rows, uid, names), names)
    items = []
    for row in rows:
        if row.id == uid or not complete(row, names):
            continue
        scores = algorithm.compare(source, profile(row, names))
        if scores.forward_score > 0 and scores.reverse_score > 0:
            items.append({"candidate_id": row.id, **asdict(scores)})
    items.sort(key=lambda item: (-item["score"], item["candidate_id"]))
    return {"user_id": uid, "algorithm": algorithm.name, "recommendations": items[:limit]}

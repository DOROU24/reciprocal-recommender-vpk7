"""Generate a reproducible synthetic cohort in an empty project database."""

import argparse
import hashlib
import json

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from .db import Repository, make_engine
from .features import load_features


def dataset(names, count, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return [
        tuple(dict(zip(names, row.tolist(), strict=True)) for row in rng.random((2, len(names))))
        for _ in range(count)
    ]


def generated_weights(names, count, seed):
    stream = np.random.SeedSequence(seed).spawn(1)[0]
    rng = np.random.Generator(np.random.PCG64(stream))
    return [dict(zip(names, row.tolist(), strict=True)) for row in rng.random((count, len(names)))]


def populate(db, rows, weights=None):
    cohort = list(zip(rows, [None] * len(rows) if weights is None else weights, strict=True))
    db.execute(text("LOCK TABLE users, preferences IN SHARE ROW EXCLUSIVE MODE"))
    repo = Repository(db)
    existing = sorted(repo.profiles(), key=lambda user: user.id)
    if existing:
        if len(existing) == len(rows) and all(
            profile.characteristics == traits
            and profile.initial_preferences == profile.adaptive_preferences == initial
            and profile.initial_weights
            == profile.adaptive_weights
            == (dict.fromkeys(initial, 1.0) if vector is None else vector)
            for profile, ((traits, initial), vector) in zip(existing, cohort, strict=True)
        ):
            return existing[0].id
        raise ValueError("Existing cohort differs. Use an empty database for this experiment.")
    ids = [repo.add(traits, initial, vector).id for (traits, initial), vector in cohort]
    return ids[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=("equal", "random"), default="equal")
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error("count must be positive and seed nonnegative")
    names = load_features()
    rows = dataset(names, args.count, args.seed)
    weights = generated_weights(names, args.count, args.seed) if args.weights == "random" else None
    payload = rows if weights is None else list(zip(rows, weights, strict=True))
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    with Session(make_engine()) as session, session.begin():
        first_id = populate(session, rows, weights)
    print(
        f"count={args.count} seed={args.seed} first_id={first_id} sha256={digest} weights={args.weights}"
    )


if __name__ == "__main__":
    main()

"""Elo ratings fitted to a table of match results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from src.ai.arena import MatchResult


ELO_SCALE: float = 400.0 / math.log(10.0)


def fit_elo(
    names: Sequence[str],
    results: Mapping[tuple[str, str], MatchResult],
    anchor: str,
    rounds: int = 2000,
) -> dict[str, float]:
    """Finds the ratings that best explain all results at once.

    One imaginary draw is added to every pairing. Without it, a player who wins every
    game would get an infinite rating.

    Args:
        names: All players.
        results: Match result for each (player, opponent) pair that was played.
        anchor: Player whose rating is fixed at 0.
        rounds: Number of fitting steps.

    Returns:
        Rating per player.
    """
    index = {name: row for row, name in enumerate(names)}
    points = np.zeros((len(names), len(names)))
    games = np.zeros_like(points)
    for (first, second), result in results.items():
        a, b = index[first], index[second]
        scored = result.score * result.games
        points[a, b] += scored + 0.5
        points[b, a] += result.games - scored + 0.5
        games[a, b] += result.games + 1
        games[b, a] += result.games + 1
    strength = np.ones(len(names))
    for _ in range(rounds):
        expected = games / (strength[:, None] + strength[None, :])
        strength = points.sum(axis=1) / expected.sum(axis=1)
        strength /= np.exp(np.mean(np.log(strength)))
    ratings = ELO_SCALE * np.log(strength)
    ratings -= ratings[index[anchor]]
    return {name: round(float(ratings[row]), 1) for name, row in index.items()}

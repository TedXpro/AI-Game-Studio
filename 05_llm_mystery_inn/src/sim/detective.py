"""Logic that finds the thief and the hour of the theft from what everybody says."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

from src.sim.case import HOURS, PEOPLE, Statement


def contradict(first: Statement, second: Statement) -> bool:
    """Tells whether two statements about the same hour cannot both be true."""
    if first.hour != second.hour:
        return False
    together = first.place == second.place
    return _misses(first, second.speaker, together) or _misses(second, first.speaker, together)


def possible_thefts(statements: Iterable[Statement], scene: str) -> set[tuple[str, str]]:
    """Finds every thief and hour that fit if the only lie is the thief's about that hour.

    Args:
        statements: Statements collected from the characters; some may be missing.
        scene: Place of the theft.

    Returns:
        Pairs of a name and an hour. The case is solved when all pairs name one person.
    """
    known = list(statements)
    return {(name, hour) for name in PEOPLE for hour in HOURS if _fits(name, hour, known, scene)}


def _misses(statement: Statement, other: str, together: bool) -> bool:
    """Tells whether a statement is wrong about the presence of another person."""
    return statement.companions is not None and (other in statement.companions) != together


def _fits(suspect: str, hour: str, statements: list[Statement], scene: str) -> bool:
    """Checks one theory by assuming that every other statement is true."""
    trusted = [s for s in statements if not (s.speaker == suspect and s.hour == hour)]
    if any(contradict(a, b) for a, b in combinations(trusted, 2)):
        return False
    during_theft = [s for s in trusted if s.hour == hour]
    seen_elsewhere = any(suspect in (s.companions or ()) for s in during_theft)
    return not seen_elsewhere and all(s.place != scene for s in during_theft)

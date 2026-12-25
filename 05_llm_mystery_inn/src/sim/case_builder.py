"""Creates random cases that have exactly one solution."""

from __future__ import annotations

import random

from src.sim.case import HOURS, PEOPLE, PLACES, TREASURES, Case
from src.sim.detective import possible_thefts


def build_case(seed: int) -> Case:
    """Draws cases until the statements point to the thief and to nobody else.

    Args:
        seed: Number that always produces the same case.

    Returns:
        Solvable case.
    """
    rng = random.Random(seed)
    while True:
        case = _draw_case(seed, rng)
        if possible_thefts(case.all_statements(), case.scene) == {(case.thief, case.hour)}:
            return case


def _draw_case(seed: int, rng: random.Random) -> Case:
    """Draws one case, which may still have several solutions."""
    scene, false_alibi = rng.sample(PLACES, 2)
    hour = rng.choice(HOURS)
    thief = rng.choice(PEOPLE)
    whereabouts = {(person, h): rng.choice(PLACES) for person in PEOPLE for h in HOURS}
    whereabouts[thief, hour] = scene
    for person in PEOPLE:
        if person != thief and whereabouts[person, hour] == scene:
            whereabouts[person, hour] = false_alibi
    return Case(seed, rng.choice(TREASURES), scene, hour, thief, false_alibi, whereabouts)

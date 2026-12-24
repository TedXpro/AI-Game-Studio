"""Tests of the generated cases and of the detective logic."""

from __future__ import annotations

from collections import Counter

from src.sim.case import HOURS, PEOPLE, PLACES, Statement
from src.sim.case_builder import build_case
from src.sim.detective import contradict, possible_thefts


def test_every_case_has_exactly_one_solution() -> None:
    """Solves 300 cases from the statements alone and checks who really did it."""
    thieves = Counter()
    for seed in range(300):
        case = build_case(seed)
        assert possible_thefts(case.all_statements(), case.scene) == {(case.thief, case.hour)}
        assert case.whereabouts[case.thief, case.hour] == case.scene
        alone = [p for p in PEOPLE if case.whereabouts[p, case.hour] == case.scene]
        assert alone == [case.thief]
        thieves[case.thief] += 1
    assert set(thieves) == set(PEOPLE) and min(thieves.values()) > 45


def test_same_seed_gives_the_same_case() -> None:
    """Expects repeatable cases."""
    assert build_case(5) == build_case(5)
    assert build_case(5) != build_case(6)


def test_only_the_thief_lies_and_only_about_the_theft() -> None:
    """Compares every claim with the truth."""
    case = build_case(11)
    for person in PEOPLE:
        for hour in HOURS:
            truthful = case.statement(person, hour).place == case.whereabouts[person, hour]
            assert truthful != case.lies_about(person, hour)


def test_people_only_know_whom_they_met() -> None:
    """Expects no knowledge about people who were somewhere else."""
    case = build_case(3)
    for hour in HOURS:
        for speaker in PEOPLE:
            for subject in PEOPLE:
                known = case.claimed_place_of(speaker, subject, hour)
                if known is not None and not case.lies_about(speaker, hour):
                    assert known == case.whereabouts[subject, hour]
                    assert known in PLACES


def test_contradictions_are_found() -> None:
    """Checks agreeing, conflicting and unrelated statements."""
    mira = Statement("Mira", "ten", "kitchen", frozenset({"Edda"}))
    edda = Statement("Edda", "ten", "kitchen", frozenset({"Mira"}))
    ruben = Statement("Ruben", "ten", "kitchen", frozenset())
    assert not contradict(mira, edda)
    assert contradict(mira, ruben)
    assert not contradict(mira, Statement("Ruben", "nine", "kitchen", frozenset()))
    assert not contradict(edda, Statement("Mira", "ten", "kitchen", None))
    assert contradict(edda, Statement("Mira", "ten", "stable", None))


def test_missing_statements_leave_the_case_open() -> None:
    """Expects several suspects when nobody has been asked yet."""
    case = build_case(0)
    assert len(possible_thefts([], case.scene)) == len(PEOPLE) * len(HOURS)

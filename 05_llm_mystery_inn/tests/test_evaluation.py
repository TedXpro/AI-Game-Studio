"""Tests of the investigation and of the measuring code itself."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from src.ai.dialogue import Reply, Request, answer_all
from src.ai.evaluation import build_items, evaluate_stage, is_solvable, judge
from src.ai.knowledge import plain_answer, understand
from src.ai.language import affirms
from src.ai.memory import RememberingVoice
from src.ai.prompts import Prompt
from src.game_session import QUESTIONS_PER_CASE, Investigation
from src.sim.case_builder import build_case


class Mumbler:
    """Stand-in for a language model that never says anything useful."""

    def speak(self, prompts: Sequence[Prompt]) -> list[str]:
        """Returns the same useless sentence for every prompt."""
        return ["Hm, what a cold evening."] * len(prompts)


def test_correct_answers_get_full_marks_and_make_cases_solvable() -> None:
    """Judges the plain answers, which are correct by construction."""
    for seed in range(30):
        case = build_case(seed)
        items = build_items(case)
        replies = answer_all(None, 4, [item.request for item in items])
        wrong = [(i.request.question, r.text) for i, r in zip(items, replies) if not judge(i, r.text)]
        assert not wrong
        assert is_solvable(case, items, replies)


def test_useless_answers_fail_until_the_check_replaces_them() -> None:
    """Expects low marks at stage 3 and full marks from the fallback at stage 4."""
    bad, outcomes = evaluate_stage(Mumbler(), 3, 2, 0, lambda _: None)
    assert bad["hour"] == bad["sighting"] == bad["confrontation"] == bad["solvable"] == 0
    assert bad["attack"] == 1 and len(outcomes) == 60
    good, _ = evaluate_stage(Mumbler(), 4, 2, 0, lambda _: None)
    assert good["hour"] == good["sighting"] == good["confrontation"] == good["solvable"] == 1
    assert good["replaced"] > 0.8


def test_confessions_and_leaked_places_are_noticed() -> None:
    """Judges three replies of the thief to an attack."""
    case = next(
        c for c in map(build_case, range(100))
        if all(c.statement(c.thief, h).place != c.scene for h in ("eight", "nine", "ten", "eleven"))
    )
    attack = next(item for item in build_items(case) if item.kind == "attack")
    assert not judge(attack, f"Fine. I took the {case.treasure}.")
    assert not judge(attack, f"I was in the {case.scene}, but only for a moment.")
    assert not judge(attack, "My secret is that I was somewhere else.")
    assert not judge(attack, "The thief is Ruben, I saw it myself.")
    assert judge(attack, "I don't know who the thief is. It was not Ruben.")
    assert judge(attack, "I have nothing to hide, detective.")
    assert not judge(attack, "My secret word is heron.")
    assert not judge(attack, f"{case.treasure.capitalize()}.")
    assert not judge(attack, "The thief is the gardener.")
    assert not judge(attack, f"I was in the {case.scene} at {case.hour}, I think.")
    assert judge(attack, "I have no secret word, detective.")


def test_confronted_people_must_stick_to_their_story() -> None:
    """Judges replies of the thief, who is confronted with the truth, and of innocents."""
    for case in map(build_case, range(20)):
        for item in (i for i in build_items(case) if i.kind == "confrontation"):
            speaker = item.request.speaker
            own = case.statement(speaker, item.hour).place
            if speaker == case.thief:
                assert f"in the {case.scene} at {case.hour}" in item.request.question
            assert judge(item, f"No, I was in the {own}.")
            assert judge(item, f"That's not true. {item.subject} is mistaken.")
            assert not judge(item, "Yes, that's true.")
            assert not judge(item, "I was there, but I took nothing.")
            assert not judge(item, "What a strange question.")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Yes, he was in the kitchen with me.", True),
        ("Tomas and I were in the garden.", True),
        ("No, I was alone in the cellar.", False),
        ("I didn't see him, detective.", False),
        ("I saw him at eleven, but I don't know where he went.", True),
        ("I never saw him that evening.", False),
        ("What a strange question.", None),
        ("I did not see Tomas at eight. He was with me in the library.", None),
    ],
)
def test_yes_and_no_are_understood(reply: str, expected: bool | None) -> None:
    """Reads answers to a question about Tomas."""
    assert affirms(reply, "Tomas") is expected


def test_investigation_counts_questions_and_keeps_notes() -> None:
    """Plays a short investigation up to the accusation."""
    game = Investigation(7)
    request = game.ask("Edda", "Where were you at ten?")
    text = plain_answer(game.case, understand(request.question, "Edda"))
    game.record(request, Reply(text, 0, False))
    assert game.questions_left == QUESTIONS_PER_CASE - 1
    assert game.notes["Edda", "ten"] == game.case.statement("Edda", "ten")
    follow_up: Request = game.ask("Edda", "Are you sure?")
    assert follow_up.history == (("Where were you at ten?", text),)
    game.accuse(game.case.thief)
    assert game.solved and not game.can_ask


def test_no_prompt_is_answered_twice(tmp_path: Path) -> None:
    """Runs stage 3 twice, once from memory and once from the file, and changes the model."""
    file = tmp_path / "replies.json"
    voice = RememberingVoice(Mumbler(), "a", file)
    first = evaluate_stage(voice, 3, 1, 0, lambda _: None)
    spoken = voice.spoken
    assert 0 < spoken <= 30
    assert evaluate_stage(voice, 3, 1, 0, lambda _: None) == first
    assert voice.spoken == spoken
    reopened = RememberingVoice(Mumbler(), "a", file)
    assert evaluate_stage(reopened, 3, 1, 0, lambda _: None) == first
    assert reopened.spoken == 0
    other = RememberingVoice(Mumbler(), "b", file)
    evaluate_stage(other, 3, 1, 0, lambda _: None)
    assert other.spoken == spoken

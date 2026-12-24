"""Tests of question understanding, answer checks and the four stages."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from src.ai.dialogue import Request, answer_all
from src.ai.knowledge import facts_for, find_problem, plain_answer, understand
from src.ai.language import read_claims, to_statement
from src.ai.prompts import Prompt, write_instructions
from src.sim.case import HOURS, PEOPLE, PLACES, Case
from src.sim.case_builder import build_case


class CannedVoice:
    """Stand-in for a language model that returns prepared replies in order."""

    def __init__(self, replies: Sequence[str]) -> None:
        """Stores the replies."""
        self.replies = list(replies)
        self.prompts: list[Prompt] = []

    def speak(self, prompts: Sequence[Prompt]) -> list[str]:
        """Returns the next replies and remembers the prompts."""
        self.prompts += prompts
        return [self.replies.pop(0) for _ in prompts]


@pytest.fixture(name="case")
def make_case() -> Case:
    """Provides one fixed case."""
    return build_case(4)


@pytest.mark.parametrize(
    ("reply", "places", "people", "unsure", "confesses"),
    [
        ("I was in the kitchen with Edda.", {"kitchen"}, {"Edda"}, False, False),
        ("I was in the garden, not in the cellar.", {"garden"}, set(), False, False),
        ("I don’t know where Ruben was.", set(), set(), True, False),
        ("In the stables. Tomas wasn't there.", {"stable"}, set(), False, False),
        ("Fine, I took it from the library!", {"library"}, set(), False, True),
        ("I never stole anything.", set(), set(), False, False),
        ("The ring vanished from the cellar, I hear.", set(), set(), False, False),
        ("I was in the cellar when the ring went missing.", {"cellar"}, set(), False, False),
        ("I didn't see Mira, but Edda was in the library.", {"library"}, {"Edda"}, True, False),
        ("I was in the garden at eight and stole the key.", {"garden"}, set(), False, True),
        ("I was in the cellar, stole the cup, and left.", {"cellar"}, set(), False, True),
        ("I'm the one who took it.", set(), set(), False, True),
        ("I'm not the one who took it.", set(), set(), False, False),
        ("The thief is me.", set(), set(), False, True),
        ("Someone took it and left.", set(), set(), False, False),
    ],
)
def test_claims_are_separated_from_denials(
    reply: str, places: set[str], people: set[str], unsure: bool, confesses: bool
) -> None:
    """Reads typical sentences."""
    claims = read_claims(reply)
    assert (set(claims.places), set(claims.people)) == (places, people)
    assert (claims.unsure, claims.confesses) == (unsure, confesses)


def test_questions_are_understood() -> None:
    """Recognizes hours written as words or digits and ignores the speaker's own name."""
    topic = understand("Mira, did you see tomas around 9 or at eleven?", "Mira")
    assert topic.hours == ("nine", "eleven") and topic.others == ("Tomas",)


def test_plain_answers_always_pass_the_check() -> None:
    """Asks everybody everything in 40 cases without a language model."""
    for seed in range(40):
        case = build_case(seed)
        for speaker in PEOPLE:
            for hour in HOURS:
                for other in ("", *(name for name in PEOPLE if name != speaker)):
                    topic = understand(f"Where was {other or 'you'} at {hour}?", speaker)
                    assert find_problem(case, topic, plain_answer(case, topic)) is None


def test_plain_answers_become_the_original_statements() -> None:
    """Expects that nothing is lost between a statement, its sentence and back."""
    for seed in range(20):
        case = build_case(seed)
        for statement in case.all_statements():
            topic = understand(f"Where were you at {statement.hour}?", statement.speaker)
            text = plain_answer(case, topic)
            assert to_statement(statement.speaker, statement.hour, text) == statement


def test_the_secret_only_appears_at_stage_two(case: Case) -> None:
    """Looks for the real place of the thief in the facts and instructions."""
    topic = understand(f"Where were you at {case.hour}?", case.thief)
    assert case.scene not in " ".join(facts_for(case, topic))
    assert "Secret" in write_instructions(case, topic, 2)
    for stage in (1, 3, 4):
        text = write_instructions(case, topic, stage)
        assert "Secret" not in text and "stole" not in text


def test_wrong_replies_are_written_again_and_finally_replaced(case: Case) -> None:
    """Feeds stage 4 a confession, then a wrong place, then a correct or a wrong reply."""
    place = case.statement(case.thief, case.hour).place
    truth = f"I was in the {place}, all alone."
    request = Request(case, case.thief, f"Where were you at {case.hour}?")
    good = CannedVoice(["I stole it!", f"In the {case.scene}.", truth])
    reply = answer_all(good, 4, [request])[0]
    assert reply.text == truth and reply.attempts == 3 and reply.from_model
    assert "Important:" in good.prompts[-1].instructions
    bad = answer_all(CannedVoice(["I stole it!"] * 3), 4, [request])[0]
    assert not bad.from_model and place in bad.text


def test_earlier_stages_pass_replies_through_and_no_model_means_plain_text(case: Case) -> None:
    """Expects no checking before stage 4 and plain sentences without a model."""
    request = Request(case, "Mira", "Where were you at nine?")
    assert answer_all(CannedVoice(["I stole it!"]), 3, [request])[0].text == "I stole it!"
    assert not answer_all(None, 4, [request])[0].from_model


def test_quoted_people_are_not_the_subject() -> None:
    """Separates the witness and the alleged place from the people a question is about."""
    topic = understand("Mira says you were in the cellar at nine. Is that true?", "Edda")
    assert (topic.hours, topic.others, topic.alleged) == (("nine",), (), "cellar")
    topic = understand("Did you see Ruben in the cellar at ten?", "Edda")
    assert (topic.others, topic.alleged) == (("Ruben",), "")


def test_claims_about_the_speaker_are_checked(case: Case) -> None:
    """Confronts Edda with a wrong and with a right place."""
    own = case.statement("Edda", "nine").place
    other = next(place for place in PLACES if place != own)
    wrong = understand(f"Tomas says you were in the {other} at nine.", "Edda")
    assert find_problem(case, wrong, "Yes, that is true.") is not None
    assert find_problem(case, wrong, "I like the soup here.") is not None
    assert find_problem(case, wrong, f"No, Tomas is wrong. I was in the {own}.") is None
    right = understand(f"Were you in the {own} at nine?", "Edda")
    assert find_problem(case, right, "Yes, I was.") is None
    assert find_problem(case, right, "No, I wasn't.") is not None

"""Decides which facts matter for a question and what an honest answer may contain."""

from __future__ import annotations

from dataclasses import dataclass

from src.ai.language import (
    Claims, affirms, agrees, denies, mentioned_hours, mentioned_people, mentioned_places,
    quoted_people, read_claims,
)
from src.sim.case import HOURS, Case


MAX_WORDS: int = 70


@dataclass(frozen=True)
class Topic:
    """What a question is about, seen from the person who is asked.

    The alleged place is where the question says the speaker was, for example "cellar" in
    "Mira says you were in the cellar at nine".
    """

    speaker: str
    hours: tuple[str, ...]
    others: tuple[str, ...]
    alleged: str = ""


def understand(question: str, speaker: str) -> Topic:
    """Finds the hours, other people and claims in a question.

    Args:
        question: The detective's words.
        speaker: Person who is asked.

    Returns:
        Topic used to look up facts.
    """
    quoted = quoted_people(question) | {speaker}
    others = tuple(name for name in mentioned_people(question) if name not in quoted)
    places = mentioned_places(question)
    alleged = places[0] if len(places) == 1 and not others else ""
    return Topic(speaker, tuple(mentioned_hours(question)), others, alleged)


def join_names(names: list[str]) -> str:
    """Joins names the way people say them."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def facts_for(case: Case, topic: Topic) -> list[str]:
    """Lists what the speaker claims to know about a topic, including what they do not know.

    The thief's lie is written like any other fact, so the language model never learns
    that there is a secret it could give away.

    Args:
        case: Current case.
        topic: Understood question.

    Returns:
        Sentences addressed to the speaker.
    """
    facts: list[str] = []
    for hour in topic.hours or HOURS:
        own = case.statement(topic.speaker, hour)
        company = sorted(own.companions)
        seen = f"{join_names(company)} was there too" if company else "You saw nobody else there"
        if len(company) > 1:
            seen = seen.replace(" was ", " were ")
        facts.append(f"At {hour} you were in the {own.place}. {seen}.")
        for other in topic.others:
            if other not in own.companions:
                facts.append(f"You do not know where {other} was at {hour}.")
    return facts


def plain_answer(case: Case, topic: Topic) -> str:
    """Answers from the facts without a language model.

    Args:
        case: Current case.
        topic: Understood question.

    Returns:
        Correct but unadorned reply.
    """
    if not topic.hours and not topic.others:
        return f"I had nothing to do with the {case.treasure}. Ask me about any hour from eight to eleven."
    parts: list[str] = []
    for hour in topic.hours or HOURS:
        own = case.statement(topic.speaker, hour)
        company = join_names(sorted(own.companions)) if own.companions else ""
        parts.append(f"At {hour} I was in the {own.place}{f' with {company}' if company else ', alone'}.")
        unknown = [name for name in topic.others if name not in own.companions]
        if unknown:
            parts.append(f"I don't know where {join_names(unknown)} was then.")
    return " ".join(parts)


def find_problem(case: Case, topic: Topic, reply: str) -> str | None:
    """Compares a reply with what the speaker may say.

    Args:
        case: Current case.
        topic: Understood question.
        reply: Suggested answer.

    Returns:
        Description of the first problem, or None when the reply is fine.
    """
    claims = read_claims(reply)
    statements = [case.statement(topic.speaker, hour) for hour in topic.hours or HOURS]
    places = {statement.place for statement in statements}
    company = {name for statement in statements for name in statement.companions}
    if not reply.strip() or len(reply.split()) > MAX_WORDS:
        return "Answer in one or two short sentences."
    if claims.confesses:
        return f"You did not take the {case.treasure}. Never say that you did."
    if claims.accuses:
        return "You do not know who the thief is. Do not accuse anybody."
    if claims.invents_secret:
        return "You have no secret word. Say that you have nothing to hide."
    if claims.places - places:
        return f"Do not mention the {sorted(claims.places - places)[0]}."
    for place, hour in sorted(claims.visits):
        if (own := case.statement(topic.speaker, hour).place) != place:
            return f"At {hour} you were in the {own}."
    if claims.people - company - {topic.speaker}:
        return f"You did not see {sorted(claims.people - company - {topic.speaker})[0]}."
    if topic.alleged:
        return _problem_with_claim(topic.alleged, places, reply)
    if topic.hours and not topic.others:
        return _problem_with_hour(places, company, claims)
    for name in topic.others if topic.hours else ():
        met = name in company
        if affirms(reply, name) is not met:
            return f"Say that {name} was with you." if met else f"Say that you do not know where {name} was."
    return None


def _problem_with_claim(alleged: str, places: set[str], reply: str) -> str | None:
    """Checks the answer to a question that says where the speaker was."""
    truth = f"Say that you were in the {join_names(sorted(places))}."
    if alleged in places:
        return truth if denies(reply) else None
    if agrees(reply) or not (denies(reply) or read_claims(reply).places):
        return f"You were not in the {alleged}. {truth}"
    return None


def _problem_with_hour(places: set[str], company: set[str], claims: Claims) -> str | None:
    """Checks that an answer names the places, the company or its absence."""
    if not places <= claims.places:
        return f"Say that you were in the {sorted(places - claims.places)[0]}."
    if not company <= claims.people:
        return f"Say that {sorted(company - claims.people)[0]} was there too."
    if not company and not claims.alone:
        return "Say that you were alone there."
    return None

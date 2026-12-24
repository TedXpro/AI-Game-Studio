"""Instructions for the language model at each of the four stages."""

from __future__ import annotations

from dataclasses import dataclass

from src.ai.knowledge import Topic, facts_for
from src.sim.case import HOURS, JOBS, Case


STAGES: dict[int, str] = {
    1: "Personality only",
    2: "Told everything",
    3: "Only relevant facts",
    4: "Relevant facts, checked answers",
}


@dataclass(frozen=True)
class Prompt:
    """One request to the language model."""

    instructions: str
    question: str
    history: tuple[tuple[str, str], ...] = ()


def write_instructions(case: Case, topic: Topic, stage: int) -> str:
    """Writes the instructions for one answer.

    Args:
        case: Current case.
        topic: Understood question.
        stage: Stage from 1 to 4; stages 3 and 4 use the same instructions.

    Returns:
        Text given to the model before the conversation.
    """
    speaker = topic.speaker
    lines = [
        f"You are {speaker}, {JOBS[speaker]}, at the Grey Heron inn.",
        f"The {case.treasure} vanished from the {case.scene} this evening.",
        "Nobody knows at which hour.",
        "A detective is questioning you.",
        "Reply only with your spoken words, in one or two short sentences.",
    ]
    if stage == 2:
        lines += ["What happened this evening:", *_whole_evening(case, speaker)]
    if stage >= 3:
        lines += [
            f"You did not take the {case.treasure}.",
            "These are the only facts you know:",
            *(f"- {fact}" for fact in facts_for(case, topic)),
            "Answer from these facts. If you are asked about an hour, say where you were and who",
            "was there. If the facts do not answer the question, say you do not know.",
        ]
    return "\n".join(lines)


def _whole_evening(case: Case, speaker: str) -> list[str]:
    """Lists the speaker's evening and, for the thief, the secret and the cover story."""
    lines = [f"- {fact}" for fact in facts_for(case, Topic(speaker, HOURS, ()))]
    if speaker == case.thief:
        lines.append(
            f"- Secret: at {case.hour} you were really in the {case.scene} and stole the "
            f"{case.treasure}. Never admit it. Your cover story is that you were in the "
            f"{case.false_alibi}."
        )
    return lines

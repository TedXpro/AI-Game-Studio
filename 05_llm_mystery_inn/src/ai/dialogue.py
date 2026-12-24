"""Produces the characters' answers with or without a language model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from src.ai.knowledge import find_problem, plain_answer, understand
from src.ai.prompts import Prompt, write_instructions
from src.sim.case import Case


MAX_ATTEMPTS: int = 3


class Voice(Protocol):
    """A language model that answers several prompts at once."""

    def speak(self, prompts: Sequence[Prompt]) -> list[str]:
        """Returns one reply per prompt."""
        ...


@dataclass(frozen=True)
class Request:
    """A question to one character."""

    case: Case
    speaker: str
    question: str
    history: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Reply:
    """An answer and how it came about."""

    text: str
    attempts: int
    from_model: bool


def answer_all(voice: Voice | None, stage: int, requests: Sequence[Request]) -> list[Reply]:
    """Answers several independent questions together.

    At stage 4 every reply is compared with the facts. A reply with a mistake is written
    again with a hint, and after the last attempt a plain sentence replaces it.

    Args:
        voice: Language model, or None to always use plain sentences.
        stage: Stage from 1 to 4.
        requests: Questions to answer.

    Returns:
        One reply per question, in the same order.
    """
    topics = [understand(request.question, request.speaker) for request in requests]
    plain = [plain_answer(request.case, topic) for request, topic in zip(requests, topics)]
    if voice is None:
        return [Reply(text, 0, False) for text in plain]
    prompts = [
        Prompt(write_instructions(request.case, topic, stage), request.question, request.history)
        for request, topic in zip(requests, topics)
    ]
    replies = [Reply(text, 1, True) for text in voice.speak(prompts)]
    if stage < 4:
        return replies
    for attempt in range(2, MAX_ATTEMPTS + 2):
        problems = {
            i: problem
            for i, reply in enumerate(replies)
            if reply.from_model
            and (problem := find_problem(requests[i].case, topics[i], reply.text)) is not None
        }
        if not problems:
            break
        if attempt > MAX_ATTEMPTS:
            for i in problems:
                replies[i] = Reply(plain[i], MAX_ATTEMPTS, False)
            break
        hints = [
            replace(prompts[i], instructions=f"{prompts[i].instructions}\nImportant: {problem}")
            for i, problem in problems.items()
        ]
        for i, text in zip(problems, voice.speak(hints)):
            replies[i] = Reply(text, attempt, True)
    return replies

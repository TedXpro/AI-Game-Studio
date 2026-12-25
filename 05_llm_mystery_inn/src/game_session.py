"""One investigation: what was asked, what was noted and how it ended."""

from __future__ import annotations

from collections import defaultdict
import random

from src.ai.dialogue import Reply, Request
from src.ai.knowledge import join_names, understand
from src.ai.language import to_statement
from src.sim.case import Statement
from src.sim.case_builder import build_case


QUESTIONS_PER_CASE: int = 14
REMEMBERED_TURNS: int = 2


class Investigation:
    """State of the current case, independent of how it is displayed."""

    def __init__(self, seed: int | None = None) -> None:
        """Opens a case.

        Args:
            seed: Number of the case, or None for a random one.
        """
        self.open_case(random.randrange(100_000) if seed is None else seed)

    def open_case(self, seed: int) -> None:
        """Replaces the current case and forgets all answers."""
        self.case = build_case(seed)
        self.notes: dict[tuple[str, str], Statement] = {}
        self.talks: dict[str, list[tuple[str, Reply]]] = defaultdict(list)
        self.questions_left = QUESTIONS_PER_CASE
        self.accused: str | None = None

    @property
    def solved(self) -> bool:
        """Tells whether the right person was accused."""
        return self.accused == self.case.thief

    @property
    def can_ask(self) -> bool:
        """Tells whether another question is allowed."""
        return self.accused is None and self.questions_left > 0

    def ask(self, speaker: str, question: str) -> Request:
        """Spends a question and prepares it for the character.

        Args:
            speaker: Person to ask.
            question: The detective's words.

        Returns:
            Request that also holds the last turns of this conversation.
        """
        self.questions_left -= 1
        recent = self.talks[speaker][-REMEMBERED_TURNS:]
        history = tuple((asked, reply.text) for asked, reply in recent)
        return Request(self.case, speaker, question, history)

    def record(self, request: Request, reply: Reply) -> None:
        """Stores an answer and notes the statement it contains, if there is one."""
        self.talks[request.speaker].append((request.question, reply))
        topic = understand(request.question, request.speaker)
        if len(topic.hours) != 1 or topic.others:
            return
        statement = to_statement(request.speaker, topic.hours[0], reply.text)
        if statement is not None:
            self.notes[request.speaker, topic.hours[0]] = statement

    def accuse(self, name: str) -> None:
        """Ends the investigation with an accusation."""
        self.accused = name

    def verdict(self) -> str:
        """Names the thief after the accusation and explains the clue that proves it."""
        case = self.case
        opening = "Solved!" if self.solved else f"It was {case.thief}, not {self.accused}."
        if not case.witnesses:
            return f"{opening} Only {case.thief}, at {case.hour}, could have taken it unseen."
        return (
            f"{opening} {case.thief} claimed to be alone in the {case.false_alibi} at {case.hour}, "
            f"but {join_names(list(case.witnesses))} were there and did not see {case.thief}."
        )

    def clues(self) -> dict[str, Statement]:
        """Returns the thief's lie and the statements against it, by speaker."""
        speakers = (self.case.thief, *self.case.witnesses)
        return {speaker: self.case.statement(speaker, self.case.hour) for speaker in speakers}

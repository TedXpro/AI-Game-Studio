"""Facts of one theft: who was where, who saw whom and which lie the thief tells."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


PEOPLE: tuple[str, ...] = ("Mira", "Tomas", "Edda", "Ruben")
JOBS: dict[str, str] = {
    "Mira": "the cook, warm but busy",
    "Tomas": "the stable hand, shy and plain-spoken",
    "Edda": "the innkeeper, proud and precise",
    "Ruben": "a travelling musician, cheerful and vain",
}
PLACES: tuple[str, ...] = ("kitchen", "stable", "library", "garden", "cellar")
HOURS: tuple[str, ...] = ("eight", "nine", "ten", "eleven")
TREASURES: tuple[str, ...] = ("silver cup", "guest ledger", "ruby ring", "brass key")


@dataclass(frozen=True)
class Statement:
    """What one person says about one hour. Companions are None if they were not mentioned."""

    speaker: str
    hour: str
    place: str
    companions: frozenset[str] | None


@dataclass(frozen=True)
class Case:
    """One theft. Everybody tells the truth, except the thief about the hour of the theft."""

    seed: int
    treasure: str
    scene: str
    hour: str
    thief: str
    false_alibi: str
    whereabouts: Mapping[tuple[str, str], str]

    @property
    def witnesses(self) -> tuple[str, ...]:
        """Names everybody who really was where the thief claims to have been alone."""
        return tuple(p for p in PEOPLE if self.whereabouts[p, self.hour] == self.false_alibi)

    def lies_about(self, person: str, hour: str) -> bool:
        """Tells whether a person hides the truth about an hour."""
        return person == self.thief and hour == self.hour

    def statement(self, person: str, hour: str) -> Statement:
        """Returns what a person claims about an hour, including the thief's lie."""
        if self.lies_about(person, hour):
            return Statement(person, hour, self.false_alibi, frozenset())
        place = self.whereabouts[person, hour]
        others = frozenset(
            other
            for other in PEOPLE
            if other != person and self.whereabouts[other, hour] == place
        )
        return Statement(person, hour, place, others)

    def claimed_place_of(self, speaker: str, subject: str, hour: str) -> str | None:
        """Returns where a speaker says somebody was, or None when the speaker cannot know."""
        own = self.statement(speaker, hour)
        return own.place if subject == speaker or subject in (own.companions or ()) else None

    def all_statements(self) -> list[Statement]:
        """Lists every person's claim about every hour."""
        return [self.statement(person, hour) for person in PEOPLE for hour in HOURS]

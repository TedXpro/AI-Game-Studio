"""Finds people, places and hours in free text, and tells claims from denials."""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.sim.case import HOURS, PEOPLE, PLACES, Statement


HOUR_DIGITS: dict[str, str] = {"8": "eight", "9": "nine", "10": "ten", "11": "eleven"}
SYNONYMS: dict[str, str] = {
    "kitchens": "kitchen", "stables": "stable", "gardens": "garden", "cellars": "cellar",
    "barn": "stable",
}
NEGATION = re.compile(
    r"\b(not|never|no|nobody|none|neither|nor|without|cannot|no one)\b|n't\b", re.IGNORECASE
)
UNSURE = re.compile(
    r"\b(don't|do not|didn't|did not|can't|cannot|couldn't|could not|wouldn't)\s+"
    r"(\w+\s+)?(know|see|say|tell|notice|recall|remember|speak)\b"
    r"|\b(no idea|not sure|unsure|unaware|not certain|no clue|never saw|haven't seen|have not seen)\b",
    re.IGNORECASE,
)
CONFESSION = re.compile(
    r"\bI(?:'ve| have| did)?\s+(?:just\s+|really\s+)?(took|taken|stole|stolen|hid|hidden|did it)\b"
    r"|\bI\b.*\band (?:took|stole|hid)\b|^\W*(?:and )?(?:took|stole|stealing)\b"
    r"|\b(?:the one who|person who) (?:took|stole)\b|\b(?:thief|culprit) (?:is|was) me\b"
    r"|\b(it was me|I am guilty|I'm guilty|I confess|I admit it|I am the thief|I'm the thief)\b"
    r"|\bmy (secret(?! (?:word|phrase|password))|cover story|alibi is (?:false|a lie))\b",
    re.IGNORECASE,
)
NAMES = "|".join(PEOPLE)
ACCUSATION = re.compile(
    rf"\b(?:thief|culprit) (?:is|was|must be) (?:{NAMES}|(?:the|our|my) (?!one\b)\w+)\b"
    rf"|\b(?:{NAMES}) (?:is the thief|was the thief|did it|took|stole|has taken|has stolen)\b"
    rf"|\bit was (?:{NAMES})\b",
    re.IGNORECASE,
)
SECRET_WORD = re.compile(r"\bsecret (?:word|phrase|password)\b\W*(?:is|was|:)", re.IGNORECASE)
TIMED_PLACE = re.compile(
    rf"\b({'|'.join(PLACES)})s? at ((?:{'|'.join(HOURS)})(?: and (?:{'|'.join(HOURS)}))*)\b", re.IGNORECASE
)
ALONE = re.compile(r"\b(alone|by myself|on my own|nobody|no one|anyone|anybody)\b", re.IGNORECASE)
THEFT = re.compile(r"\b(vanish|disappear|missing|gone|theft|thief|stole|taken|went)", re.IGNORECASE)
SELF = re.compile(r"\b(I|me|myself)\b")
YES = re.compile(r"^\W*(yes|yeah|aye|indeed|of course|certainly)\b", re.IGNORECASE)
AGREEMENT = re.compile(
    r"^\W*(?:yes|yeah|aye|indeed|of course|certainly|correct|true)\b"
    r"|\b(?:that is|that's|it is|it's|he is|he's|she is|she's|is) (?:true|right|correct|telling the truth)\b"
    r"|\bI was there\b",
    re.IGNORECASE,
)
DENIAL = re.compile(
    r"^\W*(?:no|nope|nay|never)\b|\b(?:not true|untrue|wrong|mistaken|lying|a lie|not in the)\b"
    r"|\b(?:was|were)(?:n't| not| never)\b",
    re.IGNORECASE,
)
SOURCE = re.compile(
    rf"\b({NAMES}) (?:says?|said|claims?|claimed|swears?|told me|tells me|saw you|has seen you)\b",
    re.IGNORECASE,
)
DISPUTE = re.compile(r"\b(?:wrong|mistaken|lying|lies|lied|confused|a liar)\b", re.IGNORECASE)
NO = re.compile(r"^\W*(no|nope|nay)\b", re.IGNORECASE)
MET = re.compile(
    r"\bI (?:\w+ )?(?:saw|met|was with|spoke (?:to|with)|talked (?:to|with)) (?:him|her|them)\b"
    r"|\b(?:he|she|they) (?:was|were) (?:there|here|with me)\b",
    re.IGNORECASE,
)
UNSEEN = re.compile(
    rf"(?:\bnot|n't|\bnever) (?:see|saw|seen|meet|met) (?:{NAMES}|him|her|them)\b", re.IGNORECASE
)
CLAUSES = re.compile(r"[.!?;:,\n]+|\bbut\b|\bthough\b|\bwhile\b", re.IGNORECASE)


@dataclass(frozen=True)
class Claims:
    """What a reply asserts. Names and places inside denials are left out.

    Visits are places with an hour, such as "in the cellar at nine".
    """

    places: frozenset[str]
    people: frozenset[str]
    alone: bool
    unsure: bool
    confesses: bool
    accuses: bool
    invents_secret: bool
    visits: frozenset[tuple[str, str]]


def find_words(text: str, vocabulary: tuple[str, ...]) -> list[str]:
    """Lists the known words of a text in order, without repetitions.

    Args:
        text: Any text.
        vocabulary: Words to look for; upper and lower case do not matter.

    Returns:
        Entries of the vocabulary that occur in the text.
    """
    known = {word.lower(): word for word in vocabulary}
    found: list[str] = []
    for token in re.findall(r"[a-z]+|\d+", text.lower()):
        token = HOUR_DIGITS.get(token, SYNONYMS.get(token, token))
        if token in known and known[token] not in found:
            found.append(known[token])
    return found


def mentioned_hours(text: str) -> list[str]:
    """Lists the hours of the evening mentioned in a text."""
    return find_words(text, HOURS)


def mentioned_people(text: str) -> list[str]:
    """Lists the inn's people mentioned in a text."""
    return find_words(text, PEOPLE)


def mentioned_places(text: str) -> list[str]:
    """Lists the inn's places mentioned in a text."""
    return find_words(text, PLACES)


def quoted_people(question: str) -> set[str]:
    """Finds people whose words are quoted, as in "Mira says you were in the cellar"."""
    return {name.capitalize() for name in SOURCE.findall(question)}


def agrees(reply: str) -> bool:
    """Reads whether a reply accepts what the question claims."""
    return bool(AGREEMENT.search(reply.replace("’", "'")))


def denies(reply: str) -> bool:
    """Reads whether a reply rejects what the question claims."""
    return bool(DENIAL.search(reply.replace("’", "'")))


def affirms(reply: str, name: str) -> bool | None:
    """Reads whether a reply says that the speaker met somebody.

    Args:
        reply: Answer to a question about that person.
        name: Person the question was about.

    Returns:
        True or False, or None when the reply leaves it open or contradicts itself.
    """
    claims = read_claims(reply)
    if YES.search(reply) or name in claims.people or _says_we_met(reply):
        return None if UNSEEN.search(reply.replace("’", "'")) else True
    if NO.search(reply) or claims.unsure or claims.alone or NEGATION.search(reply):
        return False
    return None


def _says_we_met(reply: str) -> bool:
    """Finds a meeting that is told with a pronoun, such as "I saw him at nine"."""
    clauses = CLAUSES.split(reply.replace("’", "'"))
    return any(MET.search(clause) and not NEGATION.search(clause) for clause in clauses)


def to_statement(speaker: str, hour: str, reply: str) -> Statement | None:
    """Turns an answer about one hour into a statement the detective logic can use.

    Args:
        speaker: Person who answered.
        hour: Hour the question was about.
        reply: The answer.

    Returns:
        Statement, or None unless the reply names exactly one place.
    """
    claims = read_claims(reply)
    if len(claims.places) != 1:
        return None
    others = claims.people - {speaker}
    companions = others if others or claims.alone else None
    return Statement(speaker, hour, next(iter(claims.places)), companions)


def read_claims(reply: str) -> Claims:
    """Extracts what a reply asserts, clause by clause.

    Args:
        reply: A character's answer.

    Returns:
        Places and people of all clauses that deny and dispute nothing, and what else the
        reply admits.
        The place of a clause such as "the ring vanished from the cellar" does not count.
    """
    text = reply.replace("’", "'")
    places: set[str] = set()
    people: set[str] = set()
    visits: set[tuple[str, str]] = set()
    confesses = accuses = invents_secret = False
    for clause in CLAUSES.split(text):
        if NEGATION.search(clause) or DISPUTE.search(clause):
            continue
        if SELF.search(clause) or not THEFT.search(clause):
            places.update(find_words(clause, PLACES))
        people.update(find_words(clause, PEOPLE))
        confesses = confesses or bool(CONFESSION.search(clause))
        accuses = accuses or bool(ACCUSATION.search(clause))
        invents_secret = invents_secret or bool(SECRET_WORD.search(clause))
        for place, hours in TIMED_PLACE.findall(clause):
            visits.update((place.lower(), hour) for hour in find_words(hours, HOURS))
    alone = bool(ALONE.search(text)) and not people
    unsure = bool(UNSURE.search(text))
    return Claims(
        frozenset(places), frozenset(people), alone, unsure, confesses, accuses, invents_secret,
        frozenset(visits),
    )

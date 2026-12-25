"""Remembers replies, so that no prompt has to be answered twice."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from src.ai.dialogue import Voice
from src.ai.prompts import Prompt


class RememberingVoice:
    """Wraps a language model that always gives the same reply to the same prompt.

    Stages 3 and 4 begin with identical prompts, and an interrupted evaluation can continue
    with the replies it already has.
    """

    def __init__(self, voice: Voice, source: str, file: Path) -> None:
        """Loads earlier replies.

        Args:
            voice: Language model that answers new prompts.
            source: Name of the model; replies of other models are not reused.
            file: JSON file with all replies.
        """
        self._voice = voice
        self._source = source
        self._file = file
        self._replies: dict[str, str] = {}
        self.spoken = 0
        self.seconds = 0.0
        if file.exists():
            self._replies = json.loads(file.read_text(encoding="utf-8"))

    def speak(self, prompts: Sequence[Prompt]) -> list[str]:
        """Returns one reply per prompt and asks the model only for the missing ones."""
        keys = [self._key(prompt) for prompt in prompts]
        missing = {key: prompt for key, prompt in zip(keys, prompts) if key not in self._replies}
        if missing:
            start = time.perf_counter()
            replies = self._voice.speak(list(missing.values()))
            self.seconds += time.perf_counter() - start
            self.spoken += len(replies)
            self._replies.update(zip(missing, replies))
            self._save()
        return [self._replies[key] for key in keys]

    def _key(self, prompt: Prompt) -> str:
        """Identifies a prompt together with the model."""
        text = json.dumps([self._source, asdict(prompt)], sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _save(self) -> None:
        """Writes all replies under another name first, so a power cut cannot damage them."""
        unfinished = self._file.with_suffix(".partial")
        unfinished.write_text(json.dumps(self._replies, ensure_ascii=False), encoding="utf-8")
        unfinished.replace(self._file)

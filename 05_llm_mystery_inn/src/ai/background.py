"""Answers questions on a second thread, so the window never freezes."""

from __future__ import annotations

from collections.abc import Callable
from queue import Empty, SimpleQueue
import threading

from src.ai.dialogue import Reply, Request, Voice, answer_all


class BackgroundSpeaker:
    """Loads the language model and answers one question after another."""

    def __init__(self, load_voice: Callable[[], Voice | None]) -> None:
        """Starts loading.

        Args:
            load_voice: Creates the language model, or returns None to play without one.
        """
        self.status = "The characters are waking up"
        self.ready = False
        self.has_model = False
        self._load_voice = load_voice
        self._requests: SimpleQueue[tuple[int, Request]] = SimpleQueue()
        self._answers: SimpleQueue[tuple[Request, Reply]] = SimpleQueue()
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, stage: int, request: Request) -> None:
        """Queues a question."""
        self._requests.put((stage, request))

    def poll(self) -> tuple[Request, Reply] | None:
        """Returns a finished answer, or None if there is none yet."""
        try:
            return self._answers.get_nowait()
        except Empty:
            return None

    def _work(self) -> None:
        """Loads the model and then answers until the program ends."""
        voice = self._load_voice()
        self.has_model = voice is not None
        self.status = "" if voice else "Playing without a language model"
        self.ready = True
        while True:
            stage, request = self._requests.get()
            self._answers.put((request, answer_all(voice, stage, [request])[0]))

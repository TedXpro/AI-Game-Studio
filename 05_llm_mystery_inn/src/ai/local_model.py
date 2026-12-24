"""Runs a small open language model on this computer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ai.prompts import Prompt


MODEL_NAME: str = "Qwen/Qwen3-1.7B"
MODEL_FILES: tuple[str, ...] = ("*.json", "*.safetensors", "*.txt")
MAX_NEW_TOKENS: int = 70


def find_model(allow_download: bool = False) -> str | None:
    """Looks for the model in the configured and in the standard download folder.

    Args:
        allow_download: Fetches the model, about 4 GB, when it is missing.

    Returns:
        Folder of the model, or None when it is missing and may not be downloaded.
    """
    standard = Path.home() / ".cache" / "huggingface" / "hub"
    for cache in (constants.HF_HUB_CACHE, standard):
        try:
            return snapshot_download(
                MODEL_NAME, cache_dir=cache, allow_patterns=list(MODEL_FILES), local_files_only=True
            )
        except LocalEntryNotFoundError:
            continue
    if allow_download:
        return snapshot_download(MODEL_NAME, allow_patterns=list(MODEL_FILES))
    return None


def unquote(reply: str) -> str:
    """Removes quotation marks around a whole reply and keeps those inside it."""
    reply = reply.strip()
    if len(reply) > 1 and reply.count('"') == 2 and reply[0] == reply[-1] == '"':
        return reply[1:-1].strip()
    return reply


class LocalModel:
    """Answers prompts with a causal language model, several at a time."""

    def __init__(self, folder: str, batch_size: int = 8) -> None:
        """Loads the model.

        Args:
            folder: Folder returned by `find_model`.
            batch_size: Number of prompts answered together.
        """
        self.batch_size = batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        kind = torch.bfloat16 if device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(folder, dtype=kind).to(device).eval()

    def speak(self, prompts: Sequence[Prompt]) -> list[str]:
        """Answers all prompts, always choosing the most likely words."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].instructions))
        replies = [""] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            chosen = order[start : start + self.batch_size]
            for i, text in zip(chosen, self._answer([prompts[i] for i in chosen])):
                replies[i] = text
        return replies

    def _answer(self, prompts: Sequence[Prompt]) -> list[str]:
        """Answers one batch."""
        texts = [self._write_chat(prompt) for prompt in prompts]
        inputs = self._tokenizer(texts, return_tensors="pt", padding=True).to(self._model.device)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        replies = self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [unquote(reply) for reply in replies]

    def _write_chat(self, prompt: Prompt) -> str:
        """Formats the conversation the way the model was trained on."""
        messages = [{"role": "system", "content": prompt.instructions}]
        for question, answer in prompt.history:
            messages += [
                {"role": "user", "content": question}, {"role": "assistant", "content": answer},
            ]
        messages.append({"role": "user", "content": prompt.question})
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

"""Command line of the mystery game."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ai.dialogue import Voice


RESULTS = Path(__file__).resolve().parents[1] / "results"


def parse_arguments() -> argparse.Namespace:
    """Reads the command line."""
    parser = argparse.ArgumentParser(description="Mystery at the Grey Heron")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--case", type=int, help="number of the case, random if left out")
    parser.add_argument("--plain", action="store_true", help="play without a language model")
    parser.add_argument("--download", action="store_true", help="download the model (about 4 GB)")
    parser.add_argument("--evaluate", action="store_true", help="measure stages without a window")
    parser.add_argument("--stages", type=int, nargs="+", choices=(1, 2, 3, 4), default=[1, 2, 3, 4])
    parser.add_argument("--cases", type=int, default=10, help="cases per stage for --evaluate")
    parser.add_argument("--first-case", type=int, help="first case for --evaluate")
    parser.add_argument("--out", type=Path, default=RESULTS)
    return parser.parse_args()


def load_model(allow_download: bool) -> Voice | None:
    """Loads the language model, or returns None if it is not on this computer."""
    from src.ai.local_model import LocalModel, find_model

    folder = find_model(allow_download)
    return LocalModel(folder) if folder else None


def play(arguments: argparse.Namespace) -> None:
    """Opens the game window."""
    from src.ai.background import BackgroundSpeaker
    from src.game_session import Investigation
    from src.view.window import GameWindow

    speaker = BackgroundSpeaker(lambda: None if arguments.plain else load_model(arguments.download))
    GameWindow(Investigation(arguments.case), speaker, arguments.stage).run()


def evaluate(arguments: argparse.Namespace) -> None:
    """Measures the chosen stages and stores the results and all replies."""
    from src.ai.evaluation import FIRST_TEST_CASE, evaluate_stage, to_rows
    from src.ai.local_model import MODEL_NAME
    from src.ai.memory import RememberingVoice

    model = load_model(arguments.download)
    if model is None:
        raise SystemExit("The language model is missing. Add --download to fetch it (about 4 GB).")
    first = FIRST_TEST_CASE if arguments.first_case is None else arguments.first_case
    arguments.out.mkdir(parents=True, exist_ok=True)
    voice = RememberingVoice(model, MODEL_NAME, arguments.out / "replies.tmp.json")
    for stage in arguments.stages:
        summary, outcomes = evaluate_stage(voice, stage, arguments.cases, first)
        content = {"stage": stage, "cases": arguments.cases, "first_case": first, "summary": summary}
        text = json.dumps({**content, "replies": to_rows(outcomes)}, indent=1, ensure_ascii=False)
        (arguments.out / f"stage{stage}.json").write_text(text, encoding="utf-8")
        shares = ", ".join(f"{name} {value:.2f}" for name, value in summary.items())
        print(f"Stage {stage}: {shares}", flush=True)
    print(f"The model wrote {voice.spoken} new replies in {voice.seconds:.0f} s")


def main() -> None:
    """Starts the game or the evaluation."""
    arguments = parse_arguments()
    if arguments.evaluate:
        evaluate(arguments)
    else:
        play(arguments)


if __name__ == "__main__":
    main()

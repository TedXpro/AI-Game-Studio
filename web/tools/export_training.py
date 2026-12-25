"""Turns the training logs of all projects into the charts of the explanation pages.

Run from the repository root: python web/tools/export_training.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "web" / "data" / "training.json"
PERCENT_TICKS = [0, 0.25, 0.5, 0.75, 1]


def read(path: str) -> Any:
    """Loads a JSON file of the repository."""
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def mark(points: list[list[float]], x: float, label: str, place: str = "under") -> dict[str, Any]:
    """Names one point of a line, for example a saved stage."""
    return {"x": x, "y": dict(points)[x], "label": label, "place": place}


def drone_gold() -> dict[str, Any]:
    """Gold per test flight during the training of project 01."""
    log = read("01_rl_raycast_arena/checkpoints/training_history.json")
    points = [list(pair) for pair in zip(log["eval_episodes"], log["eval_cores"])]
    best = log["eval_rewards"].index(max(log["eval_rewards"]))
    champion = log["eval_episodes"][best]
    return {
        "x": {"label": "Training flights", "ticks": [0, 200, 400, 600, 800, 1000, 1200]},
        "y": {"label": "Gold per test flight", "ticks": [0, 4, 8, 12, 16], "digits": 1},
        "tip": ["After {x} flights", "{y} gold per flight"],
        "points": points,
        "marks": [mark(points, 50, "2 Novice"), mark(points, 100, "3 Skilled"),
                  mark(points, champion, "4 Champion", "over")],
    }


def quoridor_chart(key: str, label: str, tip: str) -> dict[str, Any]:
    """One percentage per round of self-play from project 03."""
    log = read("03_alphazero_quoridor/checkpoints/training_history.json")
    points = [[round_number + 1, share] for round_number, share in enumerate(log[key])]
    return {
        "x": {"label": "Rounds of self-play", "ticks": [1, 20, 40, 60, 80, 100]},
        "y": {"label": label, "ticks": PERCENT_TICKS, "percent": True},
        "tip": ["Round {x}", tip],
        "points": points,
        "level": {"y": 0.5, "label": "Even"},
    }


def quoridor_strength() -> dict[str, Any]:
    """Score against the fixed reference bot, with the three trained stages."""
    chart = quoridor_chart("reference_score", "Score against the reference bot", "{y} of the points")
    chart["marks"] = [mark(chart["points"], 4, "2 Novice"), mark(chart["points"], 12, "3 Skilled"),
                      mark(chart["points"], 100, "4 Champion", "over")]
    return chart


def hunters_chart(key: str, start: int) -> dict[str, Any]:
    """One value per check of project 04, beginning with a given round of learning."""
    log = read("04_unity_pack_hunters/training/training_history.json")
    points = [[row["Iteration"], round(row[key], 4)] for row in log if row["Iteration"] >= start]
    return {
        "x": {"label": "Rounds of learning", "ticks": [0, 100, 200, 300, 400, 500, 600]},
        "points": points,
    }


def hunters_catches() -> dict[str, Any]:
    """Share of rounds in which the pack caught the test runner."""
    chart = hunters_chart("CatchRate", 0)
    points = chart["points"]
    return chart | {
        "y": {"label": "Runners caught", "ticks": PERCENT_TICKS, "percent": True},
        "tip": ["After {x} rounds", "{y} caught"],
        "marks": [mark(points, 0, "1 Untrained", "over"), mark(points, 80, "2 Novice"),
                  mark(points, 100, "3 Skilled"), mark(points, 600, "4 Champion", "below")],
    }


def hunters_speed() -> dict[str, Any]:
    """Seconds until the catch, once the pack catches somebody regularly."""
    return hunters_chart("CatchSeconds", 80) | {
        "y": {"label": "Seconds until the catch", "ticks": [0, 10, 20, 30], "digits": 1},
        "tip": ["After {x} rounds", "{y} seconds"],
    }


def main() -> None:
    """Writes all charts into one file."""
    charts = {
        "drone-gold": drone_gold(),
        "quoridor-strength": quoridor_strength(),
        "quoridor-first": quoridor_chart(
            "first_player_wins", "Games won by the first player", "{y} won by the first player"),
        "hunters-catches": hunters_catches(),
        "hunters-speed": hunters_speed(),
    }
    TARGET.write_text(json.dumps(charts, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

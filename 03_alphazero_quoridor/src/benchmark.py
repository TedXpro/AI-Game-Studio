"""Round-robin tournament between the four stages and the hand-written opponents."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

from src.ai.arena import MatchResult, count_results, play_games, random_openings
from src.ai.mcts import BatchedSearch, SearchConfig
from src.ai.players import build_player
from src.ai.policy_value_net import PolicyValueNet
from src.ai.ratings import fit_elo
from src.ai.trainer import STAGES
from src.ai.workers import WorkerPool
from src.main import CHECKPOINT_DIR
from src.sim.board import BoardSpec


BENCHMARK_SEED: int = 70_000
BOTS: dict[str, str] = {
    "random": "Random moves",
    "lookahead1": "Hand-written bot, 1 move ahead",
    "lookahead2": "Hand-written bot, 2 moves ahead",
    "lookahead3": "Hand-written bot, 3 moves ahead",
    "lookahead4": "Hand-written bot, 4 moves ahead",
}
REFERENCE_BOT: str = "lookahead3"
STRONGEST_BOT: str = "lookahead4"
JUDGING_SIMULATIONS: int = 800
CLEAR_ADVANTAGE: float = 0.5
SEARCH_EFFORTS: tuple[int, ...] = (0, 10, 25, 50, 100, 200)


def run_benchmark(folder: Path, openings: int, simulations: int, workers: int) -> dict[str, object]:
    """Plays every pairing on openings that training never used for its decisions.

    Args:
        folder: Folder holding the stage checkpoints.
        openings: Random openings per pairing, each played from both seats.
        simulations: Search effort per move of the network players.
        workers: Number of processes.

    Returns:
        JSON-ready results with ratings and all pairings.
    """
    players = BOTS | {str(folder / file): f"Stage {n}" for n, (file, _) in STAGES.items()}
    spec = PolicyValueNet.load(folder / STAGES[4][0])[0].config.spec
    pairs = list(combinations(players, 2))
    with WorkerPool(workers) as pool:
        played = pool.matches(spec, pairs, openings, simulations, BENCHMARK_SEED)
        effort = measure_search_effort(pool, spec, str(folder / STAGES[4][0]), openings)
    by_opening = measure_openings(spec, folder / STAGES[4][0], openings, simulations)
    results = dict(zip(pairs, played))
    ratings = fit_elo(list(players), results, anchor="random")
    return {
        "openings": openings,
        "games_per_pairing": 2 * openings,
        "simulations": simulations,
        "seed": BENCHMARK_SEED,
        "elo": {players[name]: rating for name, rating in ratings.items()},
        "pairings": [
            describe_pairing(players[a], players[b], result) for (a, b), result in results.items()
        ],
        "search_effort": effort,
        "opening_balance": by_opening,
    }


def measure_search_effort(
    pool: WorkerPool, spec: BoardSpec, champion: str, openings: int
) -> list[dict[str, object]]:
    """Plays the champion with more and more simulations against one hand-written bot.

    Args:
        pool: Worker processes.
        spec: Board tables.
        champion: Path of the champion checkpoint.
        openings: Random openings per search setting.

    Returns:
        One described match per setting; 0 simulations means the network alone.
    """
    rows: list[dict[str, object]] = []
    for simulations in SEARCH_EFFORTS:
        pair = [(champion, REFERENCE_BOT)]
        result = pool.matches(spec, pair, openings, simulations, BENCHMARK_SEED)[0]
        row = describe_pairing("Stage 4", BOTS[REFERENCE_BOT], result)
        rows.append({"simulations": simulations} | row)
    return rows


def measure_openings(
    spec: BoardSpec, champion: Path, openings: int, simulations: int
) -> list[dict[str, object]]:
    """Checks how much the champion's results depend on the position it starts from.

    Args:
        spec: Board tables.
        champion: Path of the champion checkpoint.
        openings: Random openings, each played from both seats.
        simulations: Search effort per move of the champion.

    Returns:
        One described match per group of openings, sorted from losing to winning.
    """
    starts = random_openings(spec, openings, BENCHMARK_SEED)
    net = PolicyValueNet.load(champion)[0]
    judge = BatchedSearch(spec, net.evaluate, SearchConfig(simulations=JUDGING_SIMULATIONS))
    player = build_player(str(champion), spec, simulations, BENCHMARK_SEED)
    opponent = build_player(STRONGEST_BOT, spec, simulations, BENCHMARK_SEED + 1)
    games = list(enumerate(play_games(spec, player, opponent, starts)))
    groups: dict[str, list] = {"losing": [], "open": [], "winning": []}
    for opening, (start, root) in enumerate(zip(starts, judge.run(starts))):
        for seat in (0, 1):
            value = root.mean_value if start.to_move == seat else -root.mean_value
            decided = "winning" if value > 0 else "losing"
            group = decided if abs(value) >= CLEAR_ADVANTAGE else "open"
            groups[group].append(games[2 * opening + seat])
    return [
        {"judged": name} | describe_pairing("Stage 4", BOTS[STRONGEST_BOT], count_results(group))
        for name, group in groups.items()
    ]


def describe_pairing(first: str, second: str, result: MatchResult) -> dict[str, object]:
    """Converts one match result into JSON-ready values.

    Args:
        first: Display name of the player whose score is reported.
        second: Display name of the opponent.
        result: Match result.

    Returns:
        Names, counts, score and 95% interval.
    """
    low, high = result.interval()
    return {
        "player": first,
        "opponent": second,
        "wins": result.wins,
        "losses": result.losses,
        "draws": result.draws,
        "score": round(result.score, 4),
        "interval": [round(low, 4), round(high, 4)],
    }


def print_report(report: dict[str, object]) -> None:
    """Prints ratings and the champion's results.

    Args:
        report: Output of `run_benchmark`.
    """
    print(f"{'Player':34s} {'Elo':>6s}")
    for name, rating in sorted(report["elo"].items(), key=lambda item: -item[1]):
        print(f"{name:34s} {rating:6.0f}")
    print(f"\nStage 4 results over {report['games_per_pairing']} games each")
    for row in report["pairings"]:
        if row["opponent"] == "Stage 4":
            low, high = (1.0 - bound for bound in reversed(row["interval"]))
            share = 1.0 - row["score"]
            print(f"  against {row['player']:34s} {share:6.1%}  (95%: {low:.1%} to {high:.1%})")
    print(f"\nStage 4 against '{BOTS[REFERENCE_BOT]}' by simulations per move")
    for row in report["search_effort"]:
        print(f"  {row['simulations']:4d}  {row['score']:6.1%}")
    print(f"\nStage 4 against '{BOTS[STRONGEST_BOT]}' by how it judged the opening")
    for row in report["opening_balance"]:
        games = row["wins"] + row["losses"] + row["draws"]
        print(f"  {row['judged']:8s} {games:4d} games  {row['score']:6.1%}")


def main() -> None:
    """Runs the tournament and saves it next to the checkpoints."""
    parser = argparse.ArgumentParser(description="Benchmark all Quoridor players")
    parser.add_argument("--openings", type=int, default=100)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    args = parser.parse_args()
    report = run_benchmark(args.checkpoints, args.openings, args.simulations, args.workers)
    (args.checkpoints / "benchmark.json").write_text(json.dumps(report, indent=2), "utf-8")
    print_report(report)


if __name__ == "__main__":
    main()

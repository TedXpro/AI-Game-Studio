# 03 — AlphaZero-Lite Quoridor (Self-Play and Tree Search)

Quoridor is a race: walk your pawn to the far side, or place a wall to make the other player's route longer. This AI was given the rules and nothing else. It became strong by playing 28,000 games against itself.

![The trained AI playing Quoridor while its search results light up on the board](../docs/media/03_quoridor.gif)

**[Play against it in the browser](https://tedxpro.github.io/AI-Game-Studio/quoridor.html)**

---

## Results

Every player met every other in 200 games, from 100 random openings played from both sides:

| Player | Elo rating | Champion's score against it |
| :--- | :-: | :-: |
| **Stage 4: champion** | **1254** | |
| Hand-written bot, 4 moves ahead | 1170 | **64.0%** (95% interval 57–70%) |
| Hand-written bot, 3 moves ahead | 1115 | **70.0%** (63–76%) |
| Hand-written bot, 2 moves ahead | 1016 | **76.5%** (70–82%) |
| Hand-written bot, 1 move ahead | 972 | **83.5%** (78–88%) |
| Stage 3: skilled, after 12 of 100 rounds | 885 | **91.2%** (86–94%) |
| Stage 2: novice, after 4 rounds | 626 | **97.2%** (94–99%) |
| Stage 1: untrained | 58 | **99.8%** (98–100%) |
| Random moves | 0 | **100.0%** (98–100%) |

* **It is the strongest player of the tournament, but not unbeatable.** Many openings are already decided when the champion takes over: it won 89% of the games from openings that it judged clearly winning and 29% from clearly losing ones.
* **The network alone nearly keeps up with three moves of look-ahead:** 45% without any search, 71% with 200 simulations per move.
* **It found out that moving second is a big advantage.** In the last ten rounds of training, the first player won only 9% of the games.

The [**notebook**](./notebooks/03_alphazero_guide.ipynb) shows the training curves, every pairing, how much comes from the network and how much from the search, and the limits.

---

## Quick Start

```bash
cd 03_alphazero_quoridor
pip install -r requirements.txt

# 1. Play against the champion
python -m src.main

# 2. Watch it play against a hand-written bot
python -m src.main --watch

# 3. Run the tests
python -m pytest

# 4. Repeat the tournament (about 15 minutes)
python -m src.benchmark

# 5. Train from zero in a separate folder (about 3 hours); --resume continues an interrupted run
python -m src.main --headless --checkpoints my_training
```

| Key | Effect |
| :-: | :--- |
| Mouse | Move the pawn or place a wall |
| `1`–`4` | Switch the AI between untrained, novice, skilled and champion |
| `T` | Show or hide what the search is thinking |
| `O` / `S` | Change the opponent / swap sides |
| `Space` / `Esc` | New game / quit |

---

## How It Works

* **The board** ([`board.py`](./src/sim/board.py), [`graph_path.py`](./src/sim/graph_path.py)): 5×5 cells and three walls per player, stored as bit masks. A flood fill makes sure that no wall ever cuts a player off. The tests compare the engine with a second, deliberately simple version of the rules.
* **The network** ([`policy_value_net.py`](./src/ai/policy_value_net.py)): three residual blocks with 48 channels. It answers two questions about a position: which moves look promising, and who will win?
* **The search** ([`mcts.py`](./src/ai/mcts.py)): a Monte Carlo tree search follows promising moves and lets the network judge the positions it reaches. There are no random playouts and no hand-written hints.
* **Self-play** ([`self_play.py`](./src/ai/self_play.py), [`trainer.py`](./src/ai/trainer.py)): the network learns to predict what the search found and who won. A new version only replaces the champion if it scores at least 55% against it.
* **Interruptions are fine** ([`progress.py`](./src/ai/progress.py)): the complete training state is saved after every round.

```text
03_alphazero_quoridor/
├── src/
│   ├── sim/            # Board, rules, wall checks and network input
│   ├── ai/             # Network, search, self-play, training and hand-written bots
│   ├── view/           # Board window
│   ├── benchmark.py    # Tournament between all stages and bots
│   └── main.py         # Play, watch or train
├── checkpoints/        # Four stages, training log and tournament results
├── tests/              # Rules, search, learning and code standards
└── notebooks/          # Pre-executed guide
```

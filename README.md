# AI Game Studio

[![Tests](https://github.com/TedXpro/AI-Game-Studio/actions/workflows/tests.yml/badge.svg)](https://github.com/TedXpro/AI-Game-Studio/actions/workflows/tests.yml)

Five small games whose characters learn, plan or talk for themselves. Each one takes a different approach to artificial intelligence, is written from first principles, and is measured against a fair opponent.

**[Play them in the browser and see how each AI works](https://tedxpro.github.io/AI-Game-Studio/)**

| 01: a drone that learned to fly by trial and error | 02: a squad that plans its own attack |
| :-: | :-: |
| [![A drone collecting cores while its sensor rays track mines and walls](./docs/media/01_raycast_arena.gif)](./01_rl_raycast_arena/README.md) | [![Three operators planning routes around enemy sightlines and winning a battle](./docs/media/02_squad_goap.gif)](./02_goap_tactical_squad/README.md) |
| **03: a board game AI that taught itself** | **05: witnesses who talk, and never spoil the mystery** |
| [![The trained AI winning a game of Quoridor](./docs/media/03_quoridor.gif)](./03_alphazero_quoridor/README.md) | [![Questioning witnesses while the notebook fills up](./docs/media/05_mystery_inn.gif)](./05_llm_mystery_inn/README.md) |

**04: three hunters that learned to work together** (left: ordinary game enemies, right: the trained pack)

[![Ordinary chasers trail behind the runner while the trained pack corners it](./docs/media/04_pack_hunters.gif)](./04_unity_pack_hunters/README.md)

---

## The Projects

| # | Project | Approach | Written in | Measured result |
| :-: | :--- | :--- | :--- | :--- |
| **01** | [**Raycast Survival Arena**](./01_rl_raycast_arena/README.md) | Deep reinforcement learning (Dueling Double DQN) | Python, PyTorch | Collects 14.5 cores per flight in 500 unseen arenas; a hand-written pilot collects 14.0 but survives more often (90% against 60%) |
| **02** | [**Autonomous Tactical Squad**](./02_goap_tactical_squad/README.md) | Goal-oriented action planning, threat-aware A\* | C++20, no libraries | Wins 47% of 500 battles as a team; the same planner without teamwork wins 12% |
| **03** | [**AlphaZero-Lite Quoridor**](./03_alphazero_quoridor/README.md) | Self-play, Monte Carlo tree search, policy-value network | Python, PyTorch | Strongest of nine players in a tournament: scores 64% against a hand-written bot that looks four moves ahead, after 28,000 games against itself |
| **04** | [**Pack Hunters**](./04_unity_pack_hunters/README.md) | Multi-agent reinforcement learning (PPO with a shared policy) | C#, Unity; no machine learning library | Catches a hand-written runner in all of 1,000 unseen arenas, on average within 7 seconds |
| **05** | [**Mystery at the Grey Heron**](./05_llm_mystery_inn/README.md) | Language-model characters with checked answers | Python, Transformers | In 20 unseen cases, all 600 answers of the characters fit the case, and the secret stayed safe in all 80 attempts to get it out; told the secret and ordered to hide it, the same model confesses in every case |

---

## How Everything Is Built

All projects follow the rules in [**docs/ARCHITECTURE_STANDARDS.md**](./docs/ARCHITECTURE_STANDARDS.md):

* **Rules, AI and display are separate** (`sim/`, `ai/`, `view/`): every game runs without a window, which makes training and testing fast.
* **Four stages on keys `1` to `4`**: every game lets you switch live between an untrained or simple AI and the best one.
* **Measured on situations the AI has never seen**, with confidence intervals and a hand-written opponent wherever one makes sense. The READMEs also say where the simple solution wins.
* **Short files**: at most 250 lines each, documented in headers, without inline comments. The tests enforce it.
* **A notebook for each project** explains the method, shows the charts and lists the limits.
* **Fixed seeds**: the same command gives the same result.

```mermaid
flowchart LR
    Sim["sim/ (rules and world)"] -- "what the AI can sense" --> AI["ai/ (network, planner, search or language model)"]
    AI -- "action" --> Sim
    Sim -. "state" .-> View["view/ (window)"]
    AI -. "what the AI is thinking" .-> View
```

---

## Repository Layout

```text
AI-Game-Studio/
├── 01_rl_raycast_arena/      # Python and PyTorch
├── 02_goap_tactical_squad/   # C++20
├── 03_alphazero_quoridor/    # Python and PyTorch
├── 04_unity_pack_hunters/    # C# (.NET 8) and Unity 6
├── 05_llm_mystery_inn/       # Python and Transformers
├── web/                      # Browser demos, plain JavaScript
└── docs/                     # Code standards and recordings
```

Every project folder has its own README with the commands to run it.

---

## License

Released under the [MIT License](./LICENSE).

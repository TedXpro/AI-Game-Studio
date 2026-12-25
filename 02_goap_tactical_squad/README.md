# 02 — Autonomous Tactical Squad (GOAP & Multi-Agent AI)

A real-time squad simulation in **Modern C++20** with zero external dependencies. Three Alpha operators (**Scout**, **Vanguard**, **Medic**) attack a compound held by 4 Raiders. Nobody scripts their moves: each operator plans its own actions with **Goal-Oriented Action Planning (GOAP)**, moves with **threat-aware A\***, and shares what it sees through a **squad blackboard**.

![Stage 4 squad winning a battle, with live goals, plans and A* paths](../docs/media/02_squad_goap.gif)

**[Watch its battles in the browser](https://tedxpro.github.io/AI-Game-Studio/squad.html)**

---

## Results

Each stage fought the same 500 seeded battles. A win means all 4 Raiders are down with at least one operator alive, within 220 ticks.

| Stage | Win rate (95% interval) | Avg operators alive | Avg Raiders down | Wiped out |
| :--- | :-: | :-: | :-: | :-: |
| **1 — Blind Patrol** | `0.0%` (0–0.8) | `1.76` | `1.30` | `11%` |
| **2 — Greedy Rush** | `0.0%` (0–0.8) | `0.01` | `1.85` | `99%` |
| **3 — Solo GOAP** | `11.6%` (9.1–14.7) | `0.23` | `1.47` | `87%` |
| **4 — Squad GOAP** | **`46.6%`** (42.3–51.0) | `1.09` | `2.70` | `49%` |

Stage 1 keeps the most operators alive only because it avoids the fight until time runs out.

The [**notebook**](./notebooks/02_goap_squad_guide.ipynb) explains the maths, charts these results and covers their limits.

---

## Quick Start (Build, Test & Run)

You need Windows and `g++` with C++20 support (MinGW-w64).

```powershell
cd 02_goap_tactical_squad

# 1. Compile the visualizer and the test suite
.\build.bat

# 2. Run the tests
.\build\run_tests.exe

# 3. Watch the squad live
.\build\tactical_squad.exe

# 4. Re-run the benchmark above and rewrite the CSV files in checkpoints/
.\build\tactical_squad.exe --headless
```

---

## Live Visualizer Hotkeys

| Key | Function |
| :--- | :--- |
| **`1`** | **Stage 1 — Blind Patrol**: random movement and opportunistic shots |
| **`2`** | **Stage 2 — Greedy Rush**: shortest path to the nearest Raider, ignoring threat, cover and supplies |
| **`3`** | **Stage 3 — Solo GOAP**: individual planning, cover and resupply, with nothing shared |
| **`4`** | **Stage 4 — Squad GOAP**: shared sightings, focus fire, reserved tiles, medic triage and a stronger aversion to threat |
| **`T`** | Toggle the enemy **threat heatmap** |
| **`P`** | Toggle each operator's planned **A\* path** |
| **`SPACE`** | Toggle normal and turbo speed |
| **`R`** | Skip to the next seeded battle |
| **`ESC`** | Close the window |

---

## How It Works

* **Symbolic world state** ([`world_state.hpp`](./include/ai/world_state.hpp)): 13 yes/no facts packed into a 32-bit integer, so checking a precondition is one masked comparison and the planning heuristic is a `std::popcount`.
* **GOAP planner** ([`goap_planner.cpp`](./src/ai/goap_planner.cpp)): A\* over symbolic states finds the cheapest action sequence, such as `TakeCover -> ResupplyAmmo -> FireFromCover` or `RouteToAlly -> HealTeammate`. The squad replans every tick.
* **Threat-aware A\*** ([`pathfinder.cpp`](./src/ai/pathfinder.cpp)): tiles in enemy sightlines cost more and tiles beside cover cost less. The heuristic is scaled by the cheapest possible step so it never overestimates, and a test checks 28,239 paths against Dijkstra's algorithm.
* **Squad blackboard** ([`blackboard.hpp`](./include/ai/blackboard.hpp)): pools sightings, picks one focus target, reserves tiles so operators don't crowd the same cover, and sends the Medic to the weakest ally.

```text
02_goap_tactical_squad/
├── checkpoints/     # Benchmark CSVs written by the headless tournament
├── notebooks/       # Pre-executed guide: maths, charts and limits
├── include/, src/
│   ├── sim/         # Deterministic grid, line of sight, cover, combat and Raider behaviour
│   ├── ai/          # World state, GOAP planner, A*, blackboard and tournament
│   └── view/        # 60 FPS Win32 GDI renderer and telemetry HUD
└── tests/           # Code standards, simulation, planner and A* optimality checks
```

To re-run the notebook: `pip install jupyter pandas matplotlib`.

# 01 — Raycast Survival Arena (Deep Reinforcement Learning)

An autonomous 2D survival and target-interception environment where a **Scout Drone** learns navigation, dynamic mine avoidance, and energy core harvesting **from scratch** using **Double Deep Q-Networks (Double DQN)** and **Egocentric 2D LiDAR Raycasting**.

![The champion drone collecting cores while its sensor rays track mines and walls](../docs/media/01_raycast_arena.gif)

**[Race it in the browser](https://tedxpro.github.io/AI-Game-Studio/drone.html)**

---

## AI & Machine Learning Concepts

* **Egocentric Markov Decision Process (MDP)**:
  * **Observation Space ($\mathbb{R}^{133}$)**: 32 LiDAR rays spanning $360^\circ$ around the drone's nose $\times$ 3 occluded proximity channels (`Wall`, `Hazard`, `Core`) + 32 Doppler obstacle closing-velocity rates ($\Delta\text{proximity}_t$) + 5 body-frame proprioception & target-compass features ($v_{\text{fwd}}, v_{\text{lat}}, \cos\Delta\phi, \sin\Delta\phi, d_{\text{core}}$).
  * **Symmetric Action Space ($|\mathcal{A}| = 6$)**: `COAST`, `THRUST`, `TURN_LEFT`, `TURN_RIGHT`, `THRUST_LEFT`, `THRUST_RIGHT`.
  * **Safety-Aware Reward Shaping**: $+12.0$ per harvested core, $-35.0$ terminal crash penalty, smooth close-clearance repulsion buffer, and $+0.05 \cdot (d_{t-1} - d_t)$ potential-based progress shaping.
* **Dueling Double Deep Q-Network (`PyTorch`)**:
  * LayerNorm-stabilized Dueling MLP (`133 -> 160 -> 160 -> V(s) + A(s, a)`) decomposing state danger from steering advantage.
  * **Pre-Allocated NumPy Replay Buffer** ($200,000$ transitions) breaking temporal correlation.
  * **Decoupled Action Selection & Evaluation**: Online network $Q_\theta$ selects $a^* = \arg\max_{a'} Q_\theta(s_{t+1}, a')$, while Polyak-averaged target network $Q_{\theta^-}$ evaluates $Q_{\theta^-}(s_{t+1}, a^*)$.
  * **Held Actions & Multi-Step Returns**: Each choice is held for 2 ticks and judged by the rewards of the next 6, so a crash is traced back to the moves that caused it.

---

## Modular Architecture (All Files Strictly <= 250 LOC)

```text
01_rl_raycast_arena/
├── checkpoints/
│   ├── milestone_1_ep000.pt        # [1] Stage 1: Untrained baseline
│   ├── milestone_2_ep050.pt        # [2] Stage 2: Early novice (wall avoidance)
│   ├── milestone_3_ep100.pt        # [3] Stage 3: Skilled core harvester
│   ├── best_dqn.pt                 # [4] Stage 4: Champion Dueling-Doppler brain
│   ├── training_history.json       # Full 1,200-episode progression telemetry
│   └── benchmark.json              # 500-arena comparison of all pilots
├── notebooks/
│   └── 01_rl_arena_guide.ipynb     # Pre-executed interactive math & plotting guide
├── pyproject.toml                  # Pytest path configuration
├── requirements.txt                # Python dependencies
├── src/
│   ├── sim/
│   │   ├── entities.py             # Inertial kinematics, wall bounce & disc collisions
│   │   ├── raycast.py              # Vectorized 2D ray-wall, ray-circle & Doppler math
│   │   └── arena_env.py            # Headless reset() / step(action) MDP environment
│   ├── ai/
│   │   ├── q_network.py            # LayerNorm Dueling MLP Q-value network
│   │   ├── replay_buffer.py        # Contiguous NumPy circular experience memory
│   │   ├── returns.py              # Held-action multi-step returns & Bellman targets
│   │   ├── dqn_agent.py            # Double-DQN update, Polyak sync & checkpoints
│   │   ├── rule_based_pilot.py     # Hand-written opponent using the same 133 inputs
│   │   └── trainer.py              # Headless trainer, milestone saver & JSON logger
│   ├── view/
│   │   └── visualizer.py           # Pygame-CE LiDAR geometry & live Q(s, a) advantage HUD
│   ├── benchmark.py                # Flies every pilot through the same 500 unseen arenas
│   ├── race.py                     # Two pilots side by side in the same arena
│   └── main.py                     # Headless turbo CLI & [1-4] stage interactive lab
└── tests/
    ├── test_arena_and_dqn.py       # Unit tests + automated <=250 LOC & zero-comment gate
    ├── test_returns.py             # Held actions & multi-step return tests
    └── test_benchmark.py           # Hand-written pilot & benchmark tests
```

---

## Quick Start

```bash
cd 01_rl_raycast_arena
pip install -r requirements.txt

# 1. Race the champion against the hand-written pilot (SPACE = next arena)
python -m src.race

# 2. Watch the champion in endless 60 FPS mode (press 1-4 to compare stages)
python -m src.main --eval

# 3. Fly every pilot through 500 unseen arenas and rewrite checkpoints/benchmark.json
python -m src.benchmark

# 4. Train from scratch: rewrites all 4 stages + training_history.json (about 50 minutes on a laptop CPU)
python -m src.main --headless

# 5. Run the tests
python -m pytest -v
```

### Interactive Lab Hotkeys
* `1` / `2` / `3` / `4` — Hot-swap **Stage 1 (Ep 0)** $\rightarrow$ **Stage 2 (Ep 50)** $\rightarrow$ **Stage 3 (Ep 100)** $\rightarrow$ **Stage 4 (Champion)** live on screen!
* `SPACE` — Toggle **Turbo Training** vs. **60 FPS Live Watch**
* `E` — Toggle **Greedy Evaluation** ($\epsilon = 0$) vs. Exploration
* `R` — Toggle **LiDAR Ray Overlay**
* `S` / `L` — Save / Load `checkpoints/best_dqn.pt`
* `ESC` — Quit

---

## Results: 500 Unseen Arenas

Every pilot flies the same 500 arenas, none of which were used to choose the champion. The hand-written pilot gets exactly the same 133 inputs as the network.

| Pilot | Avg Score | Cores / Run | Hit a Wall | Hit a Mine | Survived 1,000 Steps |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Random actions | `-40.9` | `0.2` | `69%` | `31%` | `0%` |
| Stage 1 (untrained) | `-42.8` | `0.0` | `19%` | `78%` | `3%` |
| Stage 2 (50 episodes) | `+78.2` | `5.4` | `0%` | `88%` | `11%` |
| Stage 3 (100 episodes) | `+149.1` | `8.3` | `0%` | `58%` | `42%` |
| **Stage 4 (champion)** | **`+283.7`** | **`14.5`** | `1%` | `39%` | `60%` |
| Hand-written pilot | `+286.8` | `14.0` | `1%` | `10%` | **`90%`** |

**The champion ties the hand-written pilot.** Room by room it collects 0.5 more cores, with a 95% interval of -0.1 to +1.1, so neither is clearly ahead. They fly differently: the network collects faster, while the hand-written pilot is far more careful.

### How the first version lost, and what fixed it

The first champion collected 10.6 cores and survived 25% of its runs, well behind the hand-written pilot. Longer training runs with other settings levelled off at 10 to 11 cores, so more training alone wasn't the answer.

The cause was the decision rate. At 60 choices per second, one action hardly changes the outcome, and the network scored its best and second-best actions almost the same (typically 0.05 apart, on scores around 41). Holding each action for 2 ticks and learning from 6 ticks at once made the choices matter. The new champion collects 14.5 cores and survives 60% of its runs.

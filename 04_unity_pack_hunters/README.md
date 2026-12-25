# 04 — Pack Hunters (Multi-Agent Reinforcement Learning in C#)

You collect relics in an arena while three hunters close in. You are faster than any of them, so they can only win by cutting you off. Nobody programmed how: they learned it by playing millions of moves against runners that were learning too.

![The same round twice: ordinary chasers trail behind the runner, the trained pack corners it within seconds](../docs/media/04_pack_hunters.gif)

**[Play it in the browser](https://tedxpro.github.io/AI-Game-Studio/hunt.html)** or [in 3D with Unity](#play-it-in-3d)

---

## Results

Every pack hunted in the same 1,000 arenas, which were never used in training. A round lasts one minute, and the runner escapes with ten relics.

| Pack | Catches the hand-written runner | Seconds needed | Relics lost | Catches the trained runner |
| :--- | :-: | :-: | :-: | :-: |
| **1 — Untrained** | 0.1% (0.0–0.6) | – | 6.0 | 12.1% (10.2–14.3) |
| **2 — Novice** | 35.7% (32.8–38.7) | 26.9 | 7.1 | 32.4% (29.6–35.4) |
| **3 — Skilled** | 93.7% (92.0–95.0) | 19.8 | 2.3 | 45.6% (42.5–48.7) |
| **4 — Champion** | 100.0% (99.6–100.0) | 6.9 | 0.4 | 99.7% (99.1–99.9) |
| Rules: run straight at it | 30.3% (27.5–33.2) | 17.0 | 6.5 | 15.5% (13.4–17.9) |
| Rules: flank it | 99.4% (98.7–99.7) | 13.9 | 1.4 | 23.2% (20.7–25.9) |

Brackets show the 95% interval. The champion never met either runner in training: the hand-written one was written afterwards, and the trained one comes from a separate training run. "Run straight at it" is how enemies in many games behave.

The [**notebook**](./notebooks/04_pack_hunters_guide.ipynb) explains the learning method, shows the routes and covers the limits.

---

## Quick Start

Tests and training need the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0) and nothing else.

```bash
cd 04_unity_pack_hunters

# 1. Run the tests (about 30 seconds)
dotnet run -c Release --project tools/Tests -- .

# 2. Re-run the comparison above
P=Assets/Resources/Packs
dotnet run -c Release --project tools/Trainer -- --rounds 1000 --out training \
  --packs $P/pack_stage1.bytes,$P/pack_stage2.bytes,$P/pack_stage3.bytes,$P/pack_stage4.bytes,direct,flanking \
  --runners planning,$P/runner.bytes --route 9000008

# 3. Train a new pack from zero (about 20 minutes on four threads)
dotnet run -c Release --project tools/Trainer -- --out my_training
```

## Play It in 3D

![A round in the Unity version: three hunters close in while thin lines show which moves their network prefers](../docs/media/04_unity_view.gif)

1. Install Unity **6000.7.1f1** with Windows build support. The free Personal licence is enough.
2. Add the folder `04_unity_pack_hunters` in Unity Hub and open it.
3. Open `Assets/Scenes/Arena.unity` and press **Play**, or choose **Pack Hunters > Build for Windows** to create `Build/PackHunters.exe`.

| Key | Function |
| :--- | :--- |
| **Arrows** or **WASD** | Move |
| **Space** | Short dash, which has to recharge |
| **`1`–`4`** | Choose the pack: untrained, novice, skilled or champion |
| **T** | Show or hide the lines with the moves the network prefers |
| **Tab** | Let the hand-written runner play; new rounds start by themselves |
| **R** / **Enter** | New arena / next arena after a round |

The scene file is empty: the code in [`View`](./Assets/Scripts/View) creates all objects, materials, effects and sounds when the game starts.

---

## How It Works

* **One brain, three bodies** ([`Brains.cs`](./Assets/Scripts/Core/Ai/Brains.cs)): all hunters share a network with 28 inputs, two hidden layers of 64 neurons and nine possible moves. There is no leader and no messages between them.
* **Learning from scratch** ([`PpoLearner.cs`](./tools/Trainer/PpoLearner.cs)): PPO with generalized advantage estimation. Network, gradients and the Adam optimizer are plain C#, without a machine learning library. A test compares the gradients with numerical derivatives.
* **Shared reward** ([`Rewards.cs`](./tools/Trainer/Rewards.cs)): a catch pays every hunter the same, so blocking the way is worth as much as the final touch.
* **Moving targets** ([`Opponents.cs`](./tools/Trainer/Opponents.cs)): the runner learns at the same time, and both sides also face older versions of each other and hand-written opponents.
* **One set of rules everywhere**: the trainer, the tests and the comparison share one game core without any graphics. It targets .NET Standard 2.1, so Unity uses the very same files. Recorded steps check the browser version against this core.

```text
04_unity_pack_hunters/
├── Assets/
│   ├── Resources/          # Trained networks and the shader of the 3D view
│   └── Scripts/
│       ├── Core/Sim/       # Arena, movement, relics and rules
│       ├── Core/Ai/        # Senses, network and hand-written opponents
│       ├── View/           # 3D game for Unity: camera, figures, effects, sound
│       └── Editor/         # Builds the Windows version
├── tools/
│   ├── Core/               # Builds the core for .NET Standard 2.1, which Unity uses
│   ├── Trainer/            # PPO, self-play, comparison and recordings
│   └── Tests/              # Rules, learning code and code standards
├── training/               # Training log, comparison and recorded routes
└── notebooks/              # Pre-executed guide
```

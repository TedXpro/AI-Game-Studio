# Browser demos

Playable versions of the games in this repository. They are plain web pages without any framework or build step, and the neural networks run as ordinary JavaScript on the visitor's computer.

| Page | What you can do | What runs in the browser |
| :--- | :--- | :--- |
| [`drone.html`](./drone.html) | Race the drone of project 01 | Game rules, 32 distance rays and the Q-network |
| [`quoridor.html`](./quoridor.html) | Play Quoridor against project 03 | Rules, policy-value network and tree search in a web worker |
| [`hunt.html`](./hunt.html) | Escape the hunters of project 04 | Game rules and the hunters' shared policy network |
| [`squad.html`](./squad.html) | Watch battles of project 02 | Replays recorded by the C++ engine |

## Run

```bash
cd web
npm start        # needs Python; then open http://localhost:8080
npm test         # needs Node.js 22 or newer
```

## How we know the browser versions are right

The Python and C# versions are the originals. Each one exports recorded situations together with its own results, and the tests here repeat them:

* **Drone**: recorded steps must give the same position, sensor values and network outputs.
* **Quoridor**: legal moves, network outputs and the moves chosen by the search are compared.
* **Hunters**: senses, scores, decisions and motion are compared step by step.

## Refresh the exported files

Run these from the repository root after training a new model:

```bash
python web/tools/export_drone.py
python web/tools/export_quoridor.py
02_goap_tactical_squad/build/tactical_squad.exe --replays 8 --out web/data
dotnet run -c Release --project 04_unity_pack_hunters/tools/Trainer -- \
  --reference 04_unity_pack_hunters/Assets/Resources/Packs/pack_stage4.bytes --out web/tests/pack_steps.json
```

The hunters' files in `models/` are copies of `04_unity_pack_hunters/Assets/Resources/Packs/`.

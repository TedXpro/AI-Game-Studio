# Browser demos

Playable versions of the games in this repository. They are plain web pages without any framework or build step, and the neural networks run as ordinary JavaScript on the visitor's computer.

| Page | What you can do | What runs in the browser |
| :--- | :--- | :--- |
| [`drone.html`](./drone.html) | Race the drone of project 01 | Game rules, 32 distance rays and the Q-network |
| [`quoridor.html`](./quoridor.html) | Play Quoridor against project 03 | Rules, policy-value network and tree search in a web worker |
| [`hunt.html`](./hunt.html) | Escape the hunters of project 04 | Game rules and the hunters' shared policy network |
| [`squad.html`](./squad.html) | Watch battles of project 02 and try its planner | Replays recorded by the C++ engine, and the planner itself |
| [`inn.html`](./inn.html) | Read about project 05 and solve one of its cases | Nothing: the game needs its language model |

Below every game, the page explains how it works: what the characters sense, how they decide, how they were trained, how good they are and where they still fail.

## Run

```bash
cd web
npm start        # needs Python; then open http://localhost:8080
npm test         # needs Node.js 22 or newer
```

## Look

The site shares the white marble, gold and typefaces of [the author's portfolio](https://yohannes-woldeyes.vercel.app/):

* `css/studio.css` holds the colors, type and controls of every page; each page adds one small file of its own.
* `css/guide.css` holds the diagrams, tables and charts of the explanations.
* `js/shared/colors.js` holds the colors of everything drawn on a canvas.
* The pictures in `img/games/` show the drone, the hunters and the squad as the games draw them. The board and the inn are drawings.
* The pictures in `img/share/` appear when a page is shared in a chat or found in a search. The portfolio's `tools/make_share.py` draws them. The code after `?v=` in each page comes from the picture, so a new picture needs a new code; a test checks it.
* `fonts/` contains Cinzel, Cormorant Garamond and Plus Jakarta Sans under the SIL Open Font License, with a copy of each license.

## How we know the browser versions are right

The Python and C# versions are the originals. Each one exports recorded situations together with its own results, and the tests here repeat them:

* **Drone**: recorded steps must give the same position, sensor values and network outputs.
* **Quoridor**: legal moves, network outputs and the moves chosen by the search are compared.
* **Hunters**: senses, scores, decisions and motion are compared step by step.
* **Squad**: the planner must find the same goal and plan as the C++ engine in all 2,048 situations.
* **Charts**: `data/training.json` must match the training logs of the projects.

## Refresh the exported files

Run these from the repository root after training a new model:

```bash
python web/tools/export_drone.py
python web/tools/export_quoridor.py
python web/tools/export_training.py
02_goap_tactical_squad/build/tactical_squad.exe --replays 8 --out web/data
dotnet run -c Release --project 04_unity_pack_hunters/tools/Trainer -- \
  --reference 04_unity_pack_hunters/Assets/Resources/Packs/pack_stage4.bytes --out web/tests/pack_steps.json
g++ -std=c++20 -O2 -I 02_goap_tactical_squad/include web/tools/export_plans.cpp \
  02_goap_tactical_squad/src/ai/goap_planner.cpp -o export_plans && ./export_plans web/tests/squad_plans.json
```

The hunters' files in `models/` are copies of `04_unity_pack_hunters/Assets/Resources/Packs/`.

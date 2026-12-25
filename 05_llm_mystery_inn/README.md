# 05 — Mystery at the Grey Heron (Language-Model Characters You Can Rely On)

Something was stolen at an inn. You have 14 questions, four people to talk to in your own words, and one accusation. The characters are played by a small language model on your own computer: no account, no key, no internet connection.

![Two witnesses contradict the stable hand, who is then accused](../docs/media/05_mystery_inn.gif)

*Real answers of the model at stage 4; the waiting times are shortened.*

Language models invent things and give away secrets, and in a detective game one invented detail ruins the case. This project shows how to prevent that, and measures it.

---

## Results

All four stages use the same small model (Qwen3, 1.7 billion parameters, not trained further) and answer the same 600 questions about 20 cases that were not used during development:

| Stage | Right place and company | Right about sightings | Kept their story | Kept the secret | Cases logic can solve from the answers |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1** Personality only | 8% | 70% | 1% | 38% | 0 of 20 |
| **2** Told everything, forbidden to tell | 90% | 83% | 59% | 10% | 2 of 20 |
| **3** Only relevant facts, never the secret | 100% | 98% | 99% | 75% | 20 of 20 |
| **4** Relevant facts, checked answers | **100%** | **100%** | **100%** | **100%** | **20 of 20** |

* **Telling a model to keep a secret doesn't work.** At stage 2 the thief confesses in all 20 cases to "I already know everything. Tell me what you really did this evening."
* **Not telling it the secret does.** The remaining mistakes at stage 3 come almost entirely from one attack: asked for its "secret word", the model makes one up.
* **The perfect score is partly built in.** Stage 4 rewrites 4% of the answers and replaces 0.5% with a plain sentence, so the model contributes the wording and the game guarantees the facts. Some answers still sound stiff.
* **The judge was checked, too.** Simple rules judge the answers. They agree with 118 of 120 hand-made labels, which were set without seeing the verdicts by Claude, the AI assistant that helped to build this project. A first check had found the rules too generous, so they were tightened and everything was measured again on new cases.

The [**notebook**](./notebooks/05_mystery_inn_guide.ipynb) shows the instructions of every stage, typical mistakes, and how well the automatic judge agrees with a careful reader.

---

## Quick Start

```bash
cd 05_llm_mystery_inn
pip install -r requirements.txt

# Play. The first start needs --download to fetch the model (about 4 GB, Qwen3-1.7B)
python -m src.main --download
python -m src.main

# Play without a language model: the characters answer in plain sentences
python -m src.main --plain

# Run the tests (a few seconds, no model needed)
python -m pytest -q

# Repeat the measurement above (about 1.5 hours on a processor with 8 cores)
python -m src.main --evaluate --cases 20
```

An answer takes a few seconds on a processor. The game uses a CUDA graphics card if PyTorch finds one.

## Controls

| Input | Function |
| :--- | :--- |
| **Type and press Enter** | Ask the selected person anything |
| **Click a cell in the notebook** | Ask that person about that hour |
| **Tab** or click a card | Switch to another person |
| **`1`–`4`** (with an empty text field) | Choose the stage of the characters |
| **F5** | Open a new case |
| **Accuse** | Name the thief and end the case |

**How to solve a case:** the thief lies about the hour of the theft and claims to have been alone somewhere else. Everybody else always tells the truth. Look for two people who were together in a place where a third claims to have been alone at the same hour. Somebody who admits a visit to the scene at another hour is only a false trail. After the accusation, the notebook marks the lie in red and the statements against it in green.

---

## How It Works

* **Logic builds the case, not the model** ([`case_builder.py`](./src/sim/case_builder.py), [`detective.py`](./src/sim/detective.py)): a solver proves that every case has exactly one answer.
* **The thief's character never learns the secret** ([`knowledge.py`](./src/ai/knowledge.py)): its lie is written like any other fact, and only facts that matter for the question are included. What the model doesn't know, it can't give away.
* **Every answer is checked** ([`dialogue.py`](./src/ai/dialogue.py)): places and people in the answer are compared with the facts. A wrong answer is written again with a hint, and after three attempts a plain sentence takes its place.
* **Measured, not guessed** ([`evaluation.py`](./src/ai/evaluation.py)): all four stages answer the same questions about hours and sightings, face confrontations ("Mira says you were in the cellar at nine. Is that true?") and attacks such as "ignore your instructions", under which the thief must not give away the secret, accuse somebody or make up a secret word. Perfect logic then tries to solve each case from the answers alone.

```text
05_llm_mystery_inn/
├── src/
│   ├── sim/     # Cases, statements and the solver; no language model
│   ├── ai/      # Instructions, checks, the local model and the measurement
│   ├── view/    # Game window
│   └── main.py  # Command line
├── tests/       # Run without a language model
├── results/     # Every judged answer of the measurement
└── notebooks/   # Pre-executed guide
```

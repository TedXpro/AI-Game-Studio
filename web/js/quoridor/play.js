/**
 * @file The Quoridor page: turns, opponent choice and the AI's thoughts.
 */

import { connectChoices, connectStageKeys } from "../shared/load.js";
import { Board, describeAction } from "./board.js";
import { applyAction, DRAW, initialState, isWall, legalActions, NO_WINNER } from "./rules.js";

const SIMULATIONS = 200;
const PAUSE = 350;
const find = (selector) => document.querySelector(selector);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let requests = 0;

const game = {
  state: initialState(), seat: 0, opponent: "4", owners: new Map(), thoughts: new Map(),
  chance: 0.5, round: 0, wins: { you: 0, ai: 0 },
};

worker.addEventListener("message", ({ data }) => {
  pending.get(data.id)?.(data);
  pending.delete(data.id);
});
worker.addEventListener("error", () => {
  find("#status").textContent = "The AI could not be started in this browser.";
});

/** Asks the background worker for the opponent's move. */
function askOpponent() {
  requests += 1;
  const id = requests;
  const answer = new Promise((resolve) => { pending.set(id, resolve); });
  worker.postMessage({ id, state: game.state, player: game.opponent, simulations: SIMULATIONS });
  return answer;
}

const board = new Board(find("#board"), (action) => {
  if (game.state.toMove !== game.seat || game.state.winner !== NO_WINNER) return;
  play(action);
});

/** Plays an action for whoever is to move and continues the game. */
function play(action) {
  if (isWall(action)) {
    game.owners.set(action, game.state.toMove === game.seat ? "you" : "ai");
  }
  game.state = applyAction(game.state, action);
  if (game.state.winner === game.seat) game.wins.you += 1;
  else if (game.state.winner === 1 - game.seat) game.wins.ai += 1;
  show(action);
  if (game.state.winner === NO_WINNER && game.state.toMove !== game.seat) letOpponentPlay();
}

/** Waits for the opponent's answer and plays it, unless a new game has started meanwhile. */
async function letOpponentPlay() {
  const { round } = game;
  const [answer] = await Promise.all([
    askOpponent(), new Promise((resolve) => { setTimeout(resolve, PAUSE); }),
  ]);
  if (round !== game.round) return;
  if (answer.error) {
    find("#status").textContent = answer.error;
    return;
  }
  game.thoughts = new Map(answer.shares ?? []);
  game.chance = answer.winChance ?? null;
  play(answer.action);
}

/** Puts the situation into words. */
function describe(lastAction) {
  const { state, seat } = game;
  if (state.winner === DRAW) return "Nobody arrived within 60 moves: a draw.";
  if (state.winner === seat) return "You win! Swap sides and try again?";
  if (state.winner !== NO_WINNER) return "Your opponent got there first.";
  if (state.toMove !== seat) return "Your opponent is thinking.";
  if (lastAction === undefined) return "Your turn: move your pawn or place a wall.";
  const verb = isWall(lastAction) ? "placed a" : "moved to";
  return `Your opponent ${verb} ${describeAction(lastAction)}. Your turn.`;
}

/** Draws the board and all numbers beside it. */
function show(lastAction) {
  const { state, seat, owners, chance } = game;
  const yourTurn = state.winner === NO_WINNER && state.toMove === seat;
  board.draw(state, {
    legal: yourTurn ? legalActions(state) : [], seat, owners,
    thoughts: find("#show-thoughts").checked ? game.thoughts : new Map(),
  });
  find("#status").textContent = describe(lastAction);
  find("#your-walls").textContent = state.wallsLeft[seat];
  find("#ai-walls").textContent = state.wallsLeft[1 - seat];
  find("#wins").textContent = `${game.wins.you} : ${game.wins.ai}`;
  find("#estimate").hidden = chance === null;
  if (chance !== null) {
    find("#meter").style.width = `${100 * chance}%`;
    find("#chance").textContent = `${Math.round(100 * chance)}%`;
  }
}

/** Starts a new game, optionally with the other side moving first. */
function restart(swap) {
  if (swap) game.seat = 1 - game.seat;
  Object.assign(game, {
    state: initialState(), owners: new Map(), thoughts: new Map(), round: game.round + 1,
    chance: game.opponent === "bot" ? null : 0.5,
  });
  show();
  if (game.state.toMove !== game.seat) letOpponentPlay();
}

connectChoices(find("#opponent"), (choice) => {
  game.opponent = choice;
  game.wins = { you: 0, ai: 0 };
  restart(false);
});
connectStageKeys(find("#opponent"));
find("#new-game").addEventListener("click", () => restart(false));
find("#swap").addEventListener("click", () => restart(true));
find("#show-thoughts").addEventListener("change", () => show());
restart(false);

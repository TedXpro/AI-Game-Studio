/**
 * @file The hunting page: the player collects relics while a pack of hunters closes in.
 */

import { connectChoices, connectStageKeys, isOnScreen } from "../shared/load.js";
import { DIRECTIONS, HuntArena, RULES } from "./arena.js";
import { DirectPack, TrainedPack } from "./brains.js";
import { Controls } from "./controls.js";
import { capture, drawHunt, Trails } from "./draw.js";

const find = (selector) => document.querySelector(selector);
const canvas = find("#arena");
const controls = new Controls(canvas, find("#dash"));
const packs = new Map([["direct", new DirectPack()]]);
const best = new Map();

let seed = Math.floor(Math.random() * 1e6);
let choice = "4";
let pack = packs.get("direct");
let arena;
let trails;
let before;
let wishes;
let state = "loading";
let waiting = 0;
let lastTime = 0;

/** Loads a trained pack once and remembers it. */
async function getPack(name) {
  if (!packs.has(name)) {
    const response = await fetch(`models/pack_stage${name}.bytes`);
    if (!response.ok) throw new Error(`The pack could not be loaded (${response.status})`);
    packs.set(name, new TrainedPack(await response.arrayBuffer()));
  }
  return packs.get(name);
}

/** Shows an arena and waits for the player's first move. */
function prepare(nextArena) {
  if (nextArena) seed += 1;
  arena = new HuntArena(seed);
  trails = new Trails();
  before = capture(arena);
  wishes = arena.hunters.map(() => [0, 0]);
  controls.release();
  state = "ready";
  find("#status").textContent = "Move to start.";
}

/** Advances the game by one physics tick. */
function tick() {
  before = capture(arena);
  if (arena.ticks % RULES.ticksPerDecision === 0) {
    wishes = pack.decide(arena).map((action) => DIRECTIONS[action]);
    trails.add(arena);
  }
  arena.tick(controls.direction, wishes, controls.takeDash());
  if (arena.outcome !== "Running") finish();
}

/** Ends the round and puts the result into words. */
function finish() {
  state = "over";
  const seconds = (arena.ticks * RULES.tick).toFixed(1);
  const record = Math.max(best.get(choice) ?? 0, arena.collected);
  best.set(choice, record);
  const results = {
    Caught: `Caught after ${seconds} seconds with ${arena.collected} of ${RULES.relicsToWin} relics.`,
    Escaped: `You escaped with all ${RULES.relicsToWin} relics in ${seconds} seconds!`,
    TimeUp: `You survived the full minute with ${arena.collected} of ${RULES.relicsToWin} relics.`,
  };
  find("#status").textContent = `${results[arena.outcome]} Your best against this pack: ${record}.`;
}

/** Runs the physics at a fixed speed and draws as often as the screen allows. */
function frame(time) {
  waiting = Math.min(waiting + (time - lastTime) / 1000 / RULES.tick, 6);
  lastTime = time;
  if (state === "ready" && Math.hypot(...controls.direction) > 0) {
    state = "running";
    find("#status").textContent = `Collect ${RULES.relicsToWin} relics before the pack gets you.`;
  }
  if (state !== "running") waiting = 0;
  while (waiting >= 1 && state === "running") {
    waiting -= 1;
    tick();
  }
  drawHunt(canvas, arena, before, state === "running" ? waiting : 1, trails);
  find("#relics").textContent = `${arena.collected} of ${RULES.relicsToWin} relics`;
  find("#clock").textContent = `${Math.ceil((RULES.maxTicks - arena.ticks) * RULES.tick)} s left`;
  requestAnimationFrame(frame);
}

const choices = find("#pack-choice");
connectChoices(choices, async (name) => {
  try {
    pack = await getPack(name);
    choice = name;
    prepare(false);
  } catch (error) {
    find("#status").textContent = error.message;
  }
});
connectStageKeys(choices);
find("#next").addEventListener("click", () => prepare(true));
document.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || state !== "over" || !isOnScreen(canvas)) return;
  if (!event.target.closest("button, a")) prepare(true);
});

prepare(false);
requestAnimationFrame(frame);
choices.querySelector('[data-value="4"]').click();

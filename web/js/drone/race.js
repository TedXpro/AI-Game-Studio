/**
 * @file The race page: the player and a computer pilot fly the same room side by side.
 */

import { COLORS } from "../shared/colors.js";
import { connectChoices, connectStageKeys, isOnScreen, loadJson, loadWeights } from "../shared/load.js";
import { Arena, ARENA } from "./arena.js";
import { capture, drawArena } from "./draw.js";
import { HumanPilot, NetworkPilot, RulePilot } from "./pilots.js";
import { Sensors } from "./sensors.js";

const TICKS_PER_SECOND = 30;
const KEYS = {
  ArrowLeft: "left", ArrowRight: "right", ArrowUp: "thrust", a: "left", d: "right", w: "thrust",
};
const find = (selector) => document.querySelector(selector);

/** One side of the race: an arena, its sensors and whoever flies in it. */
class Lane {
  constructor(name, pilot, color, showRays) {
    this.canvas = find(`#${name}-arena`);
    this.score = find(`#${name}-score`);
    Object.assign(this, { pilot, color, showRays });
  }

  /** Starts a new run in the room with the given seed. */
  restart(seed) {
    this.arena = new Arena(seed);
    this.sensors = new Sensors(this.arena);
    this.before = capture(this.arena);
    this.pilot.reset();
  }

  /** Advances one tick unless this run is over. */
  tick() {
    this.before = capture(this.arena);
    if (this.arena.finished) return;
    this.arena.step(this.pilot.choose(this.sensors.observation));
    this.sensors.update();
  }

  /** Draws the arena and its score. */
  draw(share) {
    const { arena, before, color, sensors } = this;
    drawArena(this.canvas, arena, {
      before, share, color, rays: this.showRays && !arena.crashed ? sensors.rays : undefined,
    });
    const fate = arena.crashed ? "crashed" : `${Math.floor(arena.steps / TICKS_PER_SECOND)} s`;
    this.score.textContent = `${arena.collected} gold, ${fate}`;
  }
}

const human = new HumanPilot();
const player = new Lane("player", human, COLORS.sky, false);
const rival = new Lane("rival", new RulePilot(), COLORS.mint, true);
const pilots = new Map([["rules", new RulePilot()]]);
let seed = Math.floor(Math.random() * 1e6);
let running = false;
let lastTime = 0;
let waiting = 0;

/** Loads a pilot once and remembers it. */
async function getPilot(choice) {
  if (!pilots.has(choice)) {
    const stages = await loadJson("models/drone.json");
    const weights = await loadWeights(`models/drone_stage${choice}.bin`);
    pilots.set(choice, new NetworkPilot(weights, stages[Number(choice) - 1].actionHold));
  }
  return pilots.get(choice);
}

/** Shows a new room and waits for the player's first key. */
function prepare(nextRoom) {
  if (nextRoom) seed += 1;
  running = false;
  player.restart(seed);
  rival.restart(seed);
  find("#status").textContent = "Steer to start. Both of you get the same room.";
}

/** Puts the result into words. */
function describeResult() {
  const [mine, theirs] = [player.arena.collected, rival.arena.collected];
  if (mine > theirs) return `You win, ${mine} to ${theirs}.`;
  if (mine < theirs) return `The other pilot wins, ${theirs} to ${mine}.`;
  return `A draw at ${mine}.`;
}

/** Runs the physics at a fixed speed and draws as often as the screen allows. */
function frame(time) {
  waiting = Math.min(waiting + ((time - lastTime) / 1000) * TICKS_PER_SECOND, 5);
  lastTime = time;
  if (!running) waiting = 0;
  while (waiting >= 1) {
    waiting -= 1;
    player.tick();
    rival.tick();
    if (player.arena.finished && rival.arena.finished) {
      running = false;
      waiting = 1;
      find("#status").textContent = `${describeResult()} Press Next room for another try.`;
      break;
    }
  }
  const share = running ? waiting : 1;
  player.draw(share);
  rival.draw(share);
  requestAnimationFrame(frame);
}

/** Presses or releases one of the three controls. */
function steer(control, pressed) {
  human.held[control] = pressed;
  if (pressed && !running && player.arena.steps === 0) {
    running = true;
    find("#status").textContent = `Collect gold and avoid the mines for ${Math.round(ARENA.maxSteps / TICKS_PER_SECOND)} seconds.`;
  }
}

for (const [type, pressed] of [["keydown", true], ["keyup", false]]) {
  document.addEventListener(type, (event) => {
    const control = KEYS[event.key];
    if (!control || (pressed && !isOnScreen(player.canvas))) return;
    event.preventDefault();
    steer(control, pressed);
  });
}
for (const pad of document.querySelectorAll("[data-control]")) {
  pad.addEventListener("pointerdown", () => steer(pad.dataset.control, true));
  for (const type of ["pointerup", "pointerleave", "pointercancel"]) {
    pad.addEventListener(type, () => steer(pad.dataset.control, false));
  }
}
window.addEventListener("blur", () => Object.keys(human.held).forEach((key) => steer(key, false)));

const choices = find("#rival-choice");
connectChoices(choices, async (choice) => {
  try {
    rival.pilot = await getPilot(choice);
    prepare(false);
  } catch (error) {
    find("#status").textContent = error.message;
  }
});
connectStageKeys(choices);
find("#next").addEventListener("click", () => prepare(true));

prepare(false);
requestAnimationFrame(frame);
choices.querySelector('[data-value="4"]').click();

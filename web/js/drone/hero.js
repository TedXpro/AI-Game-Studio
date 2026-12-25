/**
 * @file Lets the trained drone fly on the start page, without any controls.
 */

import { COLORS } from "../shared/colors.js";
import { loadJson, loadWeights } from "../shared/load.js";
import { Arena } from "./arena.js";
import { capture, drawArena } from "./draw.js";
import { NetworkPilot } from "./pilots.js";
import { Sensors } from "./sensors.js";

const TICKS_PER_SECOND = 30;
const canvas = document.querySelector("#hero");
const still = window.matchMedia("(prefers-reduced-motion: reduce)");
const [stages, weights] = await Promise.all([
  loadJson("models/drone.json"), loadWeights("models/drone_stage4.bin"),
]);
const pilot = new NetworkPilot(weights, stages[3].actionHold);
let arena;
let sensors;
let before;
let waiting = 0;
let lastTime = 0;

/** Starts a flight in a new random room. */
function restart() {
  arena = new Arena(Math.floor(Math.random() * 1e6));
  sensors = new Sensors(arena);
  before = capture(arena);
  pilot.reset();
}

/** Advances the flight by one tick. */
function tick() {
  if (arena.finished) restart();
  before = capture(arena);
  arena.step(pilot.choose(sensors.observation));
  sensors.update();
}

/** Keeps the physics at a fixed speed and draws every frame. */
function frame(time) {
  waiting = Math.min(waiting + ((time - lastTime) / 1000) * TICKS_PER_SECOND, 3);
  lastTime = time;
  for (; waiting >= 1; waiting -= 1) tick();
  drawArena(canvas, arena, { before, share: waiting, color: COLORS.sky, rays: sensors.rays });
  if (!still.matches) requestAnimationFrame(frame);
}

restart();
requestAnimationFrame(frame);

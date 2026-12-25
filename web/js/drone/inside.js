/**
 * @file Shows what the champion senses and how it scores its six moves while it flies.
 */

import { COLORS } from "../shared/colors.js";
import { loadJson, loadWeights } from "../shared/load.js";
import { Arena, ARENA } from "./arena.js";
import { capture, drawArena } from "./draw.js";
import { NetworkPilot } from "./pilots.js";
import { Sensors } from "./sensors.js";

const TICKS_PER_SECOND = 15;
const BAR_RANGE = 2.5;
const ROWS = [COLORS.ink, COLORS.red, COLORS.gold];
const MOVES = ["Coast", "Thrust", "Turn left", "Turn right", "Thrust and turn left", "Thrust and turn right"];
const find = (selector) => document.querySelector(selector);
const canvas = find("#inside-arena");
const senses = find("#inside-senses");
const toggle = find("#inside-toggle");
const flight = { arena: null, sensors: null, before: null, scores: [] };
let pilot;
let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let visible = false;
let waiting = 0;
let lastTime = 0;

const bars = MOVES.map((name) => {
  const row = document.createElement("li");
  row.append(Object.assign(document.createElement("span"), { textContent: name }), document.createElement("i"));
  find("#inside-moves").append(row);
  return row;
});

/** Starts a flight in a new random room. */
function restart() {
  flight.arena = new Arena(Math.floor(Math.random() * 1e6));
  flight.sensors = new Sensors(flight.arena);
  flight.before = capture(flight.arena);
  pilot.reset();
}

/** Advances the flight by one tick and remembers the scores behind the move. */
function tick() {
  if (flight.arena.finished) restart();
  flight.before = capture(flight.arena);
  if (pilot.ticksLeft === 0) {
    flight.scores = pilot.qValues(flight.sensors.observation);
    showScores(flight.scores);
  }
  flight.arena.step(pilot.choose(flight.sensors.observation));
  flight.sensors.update();
}

/** Shows how much better each move is than the worst one, and marks the best. */
function showScores(scores) {
  const worst = Math.min(...scores);
  const best = Math.max(...scores);
  scores.forEach((score, i) => {
    bars[i].lastChild.style.transform = `scaleX(${Math.min(1, 0.02 + (score - worst) / BAR_RANGE)})`;
    bars[i].classList.toggle("best", score === best);
  });
  find("#inside-points").textContent = best.toFixed(0);
}

/** Fills one cell of the sensor picture. */
function cell(ctx, column, row, color, strength) {
  ctx.fillStyle = `${COLORS.ink}0f`;
  ctx.fillRect(column * 10, row * 20, 9, 18);
  ctx.globalAlpha = Math.min(1, strength);
  ctx.fillStyle = color;
  ctx.fillRect(column * 10, row * 20, 9, 18);
  ctx.globalAlpha = 1;
}

/** Draws the 128 ray inputs with the nose in the middle. */
function drawSenses(observation) {
  const density = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(senses.clientWidth * density);
  if (senses.width !== width) {
    senses.width = width;
    senses.height = width / 4;
  }
  const ctx = senses.getContext("2d");
  ctx.setTransform(width / 320, 0, 0, width / 320, 0, 0);
  ctx.clearRect(0, 0, 320, 80);
  for (let column = 0; column < ARENA.rays; column += 1) {
    const ray = (column + ARENA.rays / 2) % ARENA.rays;
    ROWS.forEach((color, row) => cell(ctx, column, row, color, observation[ray * 3 + row]));
    const speed = observation[ARENA.rays * 3 + ray];
    cell(ctx, column, 3, speed > 0 ? COLORS.red : COLORS.sky, Math.abs(speed) * 1.6);
  }
}

/** Draws the room and the senses at the current moment. */
function draw() {
  drawArena(canvas, flight.arena, {
    before: flight.before, share: waiting, color: COLORS.mint, rays: flight.sensors.rays,
  });
  drawSenses(flight.sensors.observation);
}

/** Keeps the flight at a fixed speed while somebody can see it. */
function frame(time) {
  if (!playing || !visible) return;
  waiting = Math.min(waiting + ((time - lastTime) / 1000) * TICKS_PER_SECOND, 2);
  lastTime = time;
  for (; waiting >= 1; waiting -= 1) tick();
  draw();
  requestAnimationFrame(frame);
}

/** Starts the animation again after a pause. */
function resume() {
  toggle.textContent = playing ? "Pause" : "Play";
  if (!playing || !visible) return;
  requestAnimationFrame((time) => {
    lastTime = time;
    frame(time);
  });
}

try {
  const [stages, weights] = await Promise.all([
    loadJson("models/drone.json"), loadWeights("models/drone_stage4.bin"),
  ]);
  pilot = new NetworkPilot(weights, stages[3].actionHold);
  restart();
  for (let i = 0; i < 40; i += 1) tick();
  draw();
  toggle.addEventListener("click", () => {
    playing = !playing;
    resume();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    resume();
  }).observe(canvas);
} catch (error) {
  find("#inside-moves").textContent = error.message;
}

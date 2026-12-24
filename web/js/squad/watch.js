/**
 * @file The battle viewer: choose a stage and a battle, play, pause and scrub.
 */

import { connectChoices, connectStageKeys, loadJson } from "../shared/load.js";
import { drawBattle, ROLES } from "./draw.js";

const TICKS_PER_SECOND = 6;
const find = (selector) => document.querySelector(selector);
const canvas = find("#battle");
const slider = find("#time");
const playButton = find("#play");
const view = { replay: null, battle: null, stage: 4, seed: 0, time: 0, playing: false, shown: -1 };

/** Turns names like "TakeCover -> FireFromCover" into "Take cover, then fire from cover". */
function toWords(text) {
  const plain = text.replaceAll(" -> ", ", then ").replace(/(?<=[a-z])([A-Z])/g, " $1").toLowerCase();
  return plain.charAt(0).toUpperCase() + plain.slice(1);
}

/** Lists what each member of the squad wants and plans at a tick. */
function describeCrew(tick) {
  const { replay, battle } = view;
  const items = battle.roster.flatMap(([, role, maxHealth, maxAmmo], i) => {
    if (role === 3) return [];
    const [, , health, ammo, goal, plan] = tick.units[i];
    const item = document.createElement("li");
    item.style.setProperty("--who", ROLES[role].color);
    item.classList.toggle("fallen", health <= 0);
    const name = document.createElement("b");
    name.textContent = ROLES[role].name;
    const state = document.createElement("small");
    state.textContent = health > 0
      ? `Health ${health} of ${maxHealth}, ammo ${ammo} of ${maxAmmo}` : "Fallen";
    const plans = document.createElement("small");
    plans.textContent = health > 0
      ? `${toWords(replay.texts[goal])}: ${toWords(replay.texts[plan]).toLowerCase()}` : "";
    item.append(name, state, plans);
    return [item];
  });
  find("#crew").replaceChildren(...items);
}

/** Describes the state of the battle in one sentence. */
function describeBattle(index) {
  const { battle } = view;
  const { units } = battle.ticks[index];
  const alive = (raiders) => units.filter((unit, i) =>
    (battle.roster[i][1] === 3) === raiders && unit[2] > 0).length;
  if (index < battle.ticks.length - 1) {
    return `${alive(false)} of 3 squad members against ${alive(true)} of 4 raiders.`;
  }
  if (battle.won) return `The squad wins with ${alive(false)} of 3 standing.`;
  return alive(false) > 0 ? "Time is up and raiders remain: the squad loses." : "The squad has fallen.";
}

/** Draws the current moment and updates the texts when a new tick starts. */
function render() {
  drawBattle(canvas, view.replay, view.battle, view.time, {
    danger: find("#danger").checked, routes: find("#routes").checked,
  });
  const index = Math.min(Math.ceil(view.time), view.battle.ticks.length - 1);
  if (index === view.shown) return;
  view.shown = index;
  slider.value = String(index);
  describeCrew(view.battle.ticks[index]);
  find("#status").textContent = describeBattle(index);
}

/** Starts or stops the playback. */
function setPlaying(playing) {
  view.playing = playing;
  playButton.textContent = playing ? "Pause" : "Play";
}

/** Switches to the battle for the chosen stage and seed. */
function openBattle() {
  view.battle = view.replay.battles.find((b) => b.stage === view.stage && b.seed === view.seed);
  view.time = 0;
  view.shown = -1;
  slider.max = String(view.battle.ticks.length - 1);
  setPlaying(!window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  render();
}

/** Lists all recorded battles in the drop-down menu. */
function fillBattles() {
  const seeds = [...new Set(view.replay.battles.map((battle) => battle.seed))];
  const options = seeds.map((seed, i) => new Option(`Battle ${i + 1}`, String(seed)));
  find("#seed").replaceChildren(...options);
  [view.seed] = seeds;
}

let lastTime = 0;
/** Moves the playback forward with the clock. */
function frame(now) {
  const seconds = Math.min(0.1, (now - lastTime) / 1000);
  lastTime = now;
  if (view.playing) {
    const end = view.battle.ticks.length - 1;
    view.time = Math.min(end, view.time + seconds * TICKS_PER_SECOND);
    if (view.time >= end) setPlaying(false);
  }
  render();
  requestAnimationFrame(frame);
}

playButton.addEventListener("click", () => {
  if (view.time >= view.battle.ticks.length - 1) view.time = 0;
  setPlaying(!view.playing);
});
slider.addEventListener("input", () => {
  setPlaying(false);
  view.time = Number(slider.value);
});
find("#seed").addEventListener("change", (event) => {
  view.seed = Number(event.target.value);
  openBattle();
});
connectChoices(find("#stage"), (stage) => {
  view.stage = Number(stage);
  openBattle();
});

try {
  view.replay = await loadJson("data/squad_replays.json");
  fillBattles();
  openBattle();
  connectStageKeys(find("#stage"));
  requestAnimationFrame(frame);
} catch (error) {
  find("#status").textContent = error.message;
}

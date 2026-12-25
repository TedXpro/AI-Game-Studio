/**
 * @file Draws one tick of a recorded battle on a canvas.
 */

import { COLORS } from "../shared/colors.js";

const TILE = 24;
export const ROLES = [
  { name: "Scout", color: COLORS.sky }, { name: "Vanguard", color: COLORS.plum },
  { name: "Medic", color: COLORS.mint }, { name: "Raider", color: COLORS.red },
];
const center = (tile) => (tile + 0.5) * TILE;

/** Draws the floor, walls and the danger the squad sees. */
function drawGround(ctx, replay, battle, tick, showDanger) {
  for (let i = 0; i < battle.walls.length; i += 1) {
    const x = (i % replay.width) * TILE;
    const y = Math.floor(i / replay.width) * TILE;
    const wall = battle.walls[i] === "1";
    ctx.fillStyle = wall ? COLORS.stone : COLORS.floor;
    ctx.fillRect(x, y, wall ? TILE : TILE - 1, wall ? TILE : TILE - 1);
    const danger = Number(tick.threat[i]);
    if (showDanger && danger > 0 && !wall) {
      ctx.fillStyle = `rgba(196, 61, 47, ${danger * 0.034})`;
      ctx.fillRect(x, y, TILE - 1, TILE - 1);
    }
  }
}

/** Draws medkits as crosses and ammunition as boxes. */
function drawSupplies(ctx, battle, tick) {
  battle.supplies.forEach(([x, y, medkit], i) => {
    if (tick.supplies[i] !== "1") return;
    ctx.fillStyle = medkit ? COLORS.mint : COLORS.gold;
    if (medkit) {
      ctx.fillRect(center(x) - 7, center(y) - 2, 14, 4);
      ctx.fillRect(center(x) - 2, center(y) - 7, 4, 14);
    } else {
      ctx.fillRect(center(x) - 6, center(y) - 5, 12, 10);
    }
  });
}

/** Draws the route a soldier plans to walk. */
function drawRoute(ctx, unit, color) {
  if (unit.length <= 6 || unit[2] <= 0) return;
  ctx.beginPath();
  ctx.moveTo(center(unit[0]), center(unit[1]));
  for (let i = 6; i < unit.length; i += 2) ctx.lineTo(center(unit[i]), center(unit[i + 1]));
  ctx.strokeStyle = color;
  ctx.setLineDash([4, 5]);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.setLineDash([]);
}

/** Draws a squad member as a disc with an initial and a raider as a diamond. */
function drawFigure(ctx, x, y, { name, color }) {
  ctx.fillStyle = color;
  ctx.beginPath();
  if (name === "Raider") {
    ctx.moveTo(x, y - 10);
    ctx.lineTo(x + 10, y);
    ctx.lineTo(x, y + 10);
    ctx.lineTo(x - 10, y);
    ctx.fill();
    return;
  }
  ctx.arc(x, y, 9, 0, 2 * Math.PI);
  ctx.fill();
  ctx.fillStyle = COLORS.paper;
  ctx.font = "700 11px 'Plus Jakarta Sans Variable', sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(name[0], x, y + 0.5);
}

/** Draws a soldier with a health bar, between the previous and the current tile. */
function drawSoldier(ctx, unit, before, share, [id, role, maxHealth], focus) {
  if (unit[2] <= 0) return;
  const x = center(before[0] + (unit[0] - before[0]) * share);
  const y = center(before[1] + (unit[1] - before[1]) * share);
  drawFigure(ctx, x, y, ROLES[role]);
  if (id === focus) {
    ctx.strokeStyle = COLORS.bronze;
    ctx.lineWidth = 2;
    ctx.strokeRect(x - 13, y - 13, 26, 26);
  }
  ctx.fillStyle = COLORS.faint;
  ctx.fillRect(x - 11, y - 18, 22, 4);
  ctx.fillStyle = COLORS.ink;
  ctx.fillRect(x - 11, y - 18, (22 * unit[2]) / maxHealth, 4);
}

/** Draws shots and healing as lines. */
function drawShots(ctx, shots) {
  for (const [x0, y0, x1, y1, healing] of shots) {
    ctx.beginPath();
    ctx.moveTo(center(x0), center(y0));
    ctx.lineTo(center(x1), center(y1));
    ctx.strokeStyle = healing ? COLORS.mint : COLORS.spark;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

/**
 * Draws a battle at a moment between two ticks.
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {object} replay Contents of squad_replays.json.
 * @param {object} battle One of its battles.
 * @param {number} time Tick number; fractions blend two ticks.
 * @param {{danger: boolean, routes: boolean}} show Which plans of the squad to draw.
 */
export function drawBattle(canvas, replay, battle, time, show) {
  const density = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(canvas.clientWidth * density);
  if (canvas.width !== width) {
    canvas.width = width;
    canvas.height = Math.round((width * replay.height) / replay.width);
  }
  const index = Math.min(Math.ceil(time), battle.ticks.length - 1);
  const tick = battle.ticks[index];
  const before = battle.ticks[Math.max(0, index - 1)];
  const share = index === 0 ? 1 : 1 - (index - time);
  const ctx = canvas.getContext("2d");
  const scale = width / (replay.width * TILE);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, replay.width * TILE, replay.height * TILE);
  drawGround(ctx, replay, battle, tick, show.danger);
  drawSupplies(ctx, battle, tick);
  if (show.routes) {
    tick.units.forEach((unit, i) => drawRoute(ctx, unit, ROLES[battle.roster[i][1]].color));
  }
  drawShots(ctx, tick.shots);
  tick.units.forEach((unit, i) =>
    drawSoldier(ctx, unit, before.units[i], share, battle.roster[i], tick.focus));
}

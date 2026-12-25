/**
 * @file Draws one arena on a canvas.
 */

import { COLORS } from "../shared/colors.js";
import { ARENA } from "./arena.js";
import { HIT } from "./sensors.js";

const RAY_COLORS = {
  [HIT.NONE]: `${COLORS.ivory}12`, [HIT.WALL]: `${COLORS.ivory}2b`,
  [HIT.HAZARD]: `${COLORS.red}99`, [HIT.CORE]: `${COLORS.gold}aa`,
};

/** Blends two points, so slow physics still looks smooth. */
const between = (a, b, share) => [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share];

/** Fills a circle. */
function disc(ctx, [x, y], radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

/** Draws a mine as a thick ring that lies inside its radius. */
function ring(ctx, [x, y], radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius - 3, 0, 2 * Math.PI);
  ctx.strokeStyle = color;
  ctx.lineWidth = 6;
  ctx.stroke();
}

/** Draws the sensor rays from the drone to whatever they hit. */
function drawRays(ctx, from, rays) {
  for (const { end, hit } of rays) {
    ctx.beginPath();
    ctx.moveTo(...from);
    ctx.lineTo(...end);
    ctx.strokeStyle = RAY_COLORS[hit];
    ctx.lineWidth = hit === HIT.HAZARD || hit === HIT.CORE ? 2 : 1;
    ctx.stroke();
  }
}

/** Draws the drone as an arrow pointing where it is heading. */
function drawDrone(ctx, [x, y], heading, color, crashed) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(heading);
  ctx.beginPath();
  ctx.moveTo(17, 0);
  ctx.lineTo(-11, 11);
  ctx.lineTo(-6, 0);
  ctx.lineTo(-11, -11);
  ctx.closePath();
  ctx.fillStyle = crashed ? COLORS.ash : color;
  ctx.fill();
  ctx.restore();
}

/** Remembers the parts of an arena that move. */
export function capture(arena) {
  return { position: [...arena.position], hazards: arena.hazards.map((h) => [...h]) };
}

/**
 * Draws the arena between its previous and its current tick.
 * @param {HTMLCanvasElement} canvas Canvas of 800 by 600 units.
 * @param {import("./arena.js").Arena} arena Arena to draw.
 * @param {{before: object, share: number, color: string, rays?: object[]}} options Previous
 * tick, how much of the current tick has passed, drone color and optional sensor rays.
 */
export function drawArena(canvas, arena, { before, share, color, rays }) {
  const density = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(canvas.clientWidth * density);
  if (canvas.width !== width) {
    canvas.width = width;
    canvas.height = Math.round((width * ARENA.height) / ARENA.width);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(width / ARENA.width, 0, 0, width / ARENA.width, 0, 0);
  ctx.clearRect(0, 0, ARENA.width, ARENA.height);
  const position = between(before.position, arena.position, share);
  if (rays) drawRays(ctx, position, rays);
  for (const core of arena.cores) {
    disc(ctx, core, ARENA.coreRadius + 5, `${COLORS.gold}38`);
    disc(ctx, core, ARENA.coreRadius, COLORS.gold);
  }
  arena.hazards.forEach((hazard, i) => {
    const at = between(before.hazards[i], hazard, share);
    ring(ctx, at, ARENA.hazardRadius, COLORS.red);
  });
  drawDrone(ctx, position, arena.heading, color, arena.crashed);
  ctx.strokeStyle = COLORS.bronze;
  ctx.lineWidth = 4;
  ctx.strokeRect(2, 2, ARENA.width - 4, ARENA.height - 4);
}

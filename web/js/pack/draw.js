/**
 * @file Draws the hunting arena on a canvas.
 */

import { COLORS } from "../shared/colors.js";
import { RULES } from "./arena.js";

const RUNNER = COLORS.sky;
const HUNTER = COLORS.red;
const GOLD = COLORS.gold;
const TRAIL_LENGTH = 26;

const between = (a, b, share) => [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share];

/** Fills a circle. */
function disc(ctx, [x, y], radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

/** Draws a stone pillar with a bronze edge. */
function drawPillar(ctx, center, radius) {
  disc(ctx, center, radius, COLORS.bronze);
  disc(ctx, center, radius - 0.07, COLORS.stone);
}

/** Draws where a character has just been. */
function drawTrail(ctx, points, color) {
  points.forEach((point, i) => {
    const share = (i + 1) / points.length;
    ctx.globalAlpha = 0.28 * share;
    disc(ctx, point, RULES.bodyRadius * (0.3 + 0.5 * share), color);
  });
  ctx.globalAlpha = 1;
}

/** Draws a hunter as a wedge that points where it runs. */
function drawHunter(ctx, [x, y], [vx, vy]) {
  const r = RULES.bodyRadius * 1.35;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(vy, vx));
  ctx.beginPath();
  ctx.moveTo(r * 1.15, 0);
  ctx.lineTo(-r * 0.8, r * 0.85);
  ctx.lineTo(-r * 0.4, 0);
  ctx.lineTo(-r * 0.8, -r * 0.85);
  ctx.closePath();
  ctx.fillStyle = HUNTER;
  ctx.fill();
  ctx.restore();
}

/** Draws the runner and a ring that shows how far the dash has recharged. */
function drawRunner(ctx, position, charge, caught) {
  disc(ctx, position, RULES.bodyRadius, caught ? COLORS.ash : RUNNER);
  ctx.beginPath();
  ctx.arc(...position, RULES.bodyRadius + 0.32, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * charge);
  ctx.strokeStyle = charge === 1 ? RUNNER : `${RUNNER}77`;
  ctx.lineWidth = 0.12;
  ctx.stroke();
}

/** Remembers the parts of an arena that move. */
export function capture(arena) {
  return [arena.runner, ...arena.hunters].map(({ position }) => [...position]);
}

/** Keeps the last positions of everybody, so movement stays readable. */
export class Trails {
  /** Starts without any trails. */
  constructor() {
    this.points = [];
  }

  /** Adds the current positions. */
  add(arena) {
    capture(arena).forEach((position, i) => {
      this.points[i] = [...(this.points[i] ?? []), position].slice(-TRAIL_LENGTH);
    });
  }
}

/**
 * Draws the arena between its previous and its current tick.
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {import("./arena.js").HuntArena} arena Arena to draw.
 * @param {number[][]} before Positions of the previous tick.
 * @param {number} share How much of the current tick has passed.
 * @param {Trails} trails Recent positions.
 */
export function drawHunt(canvas, arena, before, share, trails) {
  const density = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(canvas.clientWidth * density);
  if (canvas.width !== width) {
    canvas.width = width;
    canvas.height = Math.round((width * RULES.height) / RULES.width);
  }
  const ctx = canvas.getContext("2d");
  const scale = width / RULES.width;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, RULES.width, RULES.height);
  arena.pillars.forEach(({ center, radius }) => drawPillar(ctx, center, radius));
  arena.relics.forEach((relic) => {
    disc(ctx, relic, RULES.relicRadius + 0.08, COLORS.bronze);
    disc(ctx, relic, RULES.relicRadius, GOLD);
  });
  trails.points.forEach((points, i) => drawTrail(ctx, points, i === 0 ? RUNNER : HUNTER));
  arena.hunters.forEach((hunter, i) =>
    drawHunter(ctx, between(before[i + 1], hunter.position, share), hunter.velocity));
  const runner = between(before[0], arena.runner.position, share);
  drawRunner(ctx, runner, arena.dashCharge, arena.outcome === "Caught");
}

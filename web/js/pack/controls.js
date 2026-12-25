/**
 * @file Turns keys, a dragging finger or a held mouse button into a direction and a dash.
 */

import { isOnScreen } from "../shared/load.js";

const KEYS = {
  ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down",
  a: "left", d: "right", w: "up", s: "down",
};
const DRAG_REACH = 34;

/** The player's current input. */
export class Controls {
  /**
   * Starts listening.
   * @param {HTMLCanvasElement} canvas Arena that can be dragged on.
   * @param {HTMLButtonElement} dashButton Button that triggers a dash.
   */
  constructor(canvas, dashButton) {
    this.held = new Set();
    this.drag = null;
    this.dashWanted = false;
    this.listenToKeys(canvas);
    this.listenToPointer(canvas);
    dashButton.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      this.dashWanted = true;
    });
    window.addEventListener("blur", () => this.release());
  }

  /** Forgets everything that is held down. */
  release() {
    this.held.clear();
    this.drag = null;
    this.dashWanted = false;
  }

  /** Connects the arrow keys, WASD and the space bar while the arena is on screen. */
  listenToKeys(canvas) {
    document.addEventListener("keydown", (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey || !isOnScreen(canvas)) return;
      const name = KEYS[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      const onButton = event.target.closest?.("button, a");
      if (name) this.held.add(name);
      else if (event.key === " " && !onButton) this.dashWanted = !event.repeat;
      else return;
      event.preventDefault();
    });
    document.addEventListener("keyup", (event) => {
      this.held.delete(KEYS[event.key.length === 1 ? event.key.toLowerCase() : event.key]);
    });
  }

  /** Makes the arena work like a joystick that starts wherever it is touched. */
  listenToPointer(canvas) {
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      this.drag = { from: [event.clientX, event.clientY], to: [event.clientX, event.clientY] };
    });
    canvas.addEventListener("pointermove", (event) => {
      if (this.drag) this.drag.to = [event.clientX, event.clientY];
    });
    for (const type of ["pointerup", "pointercancel"]) {
      canvas.addEventListener(type, () => { this.drag = null; });
    }
  }

  /** Returns the wanted direction, at most one unit long. */
  get direction() {
    if (this.drag) {
      const [x, y] = this.drag.to.map((v, i) => v - this.drag.from[i]);
      const length = Math.hypot(x, y);
      return length < 6 ? [0, 0] : [x, y].map((v) => v / Math.max(length, DRAG_REACH));
    }
    const axis = (more, less) => Number(this.held.has(more)) - Number(this.held.has(less));
    const [x, y] = [axis("right", "left"), axis("down", "up")];
    const length = Math.max(1, Math.hypot(x, y));
    return [x / length, y / length];
  }

  /** Reports a wanted dash once. */
  takeDash() {
    const wanted = this.dashWanted;
    this.dashWanted = false;
    return wanted;
  }
}

/**
 * @file Draws a line chart with named points, a crosshair and a table of all values.
 */

const SVG = "http://www.w3.org/2000/svg";
const HEIGHT = 340;
const EDGE = { left: 46, right: 20, top: 34, bottom: 52 };
const PLACES = {
  under: { dx: 11, dy: 20, anchor: "start" },
  over: { dx: 4, dy: -14, anchor: "start" },
  below: { dx: 4, dy: 26, anchor: "end" },
};

/** Creates an SVG element with attributes, text and children. */
function shape(name, attributes = {}, content = []) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  element.append(...[content].flat());
  return element;
}

/** Creates an HTML element with a class and children. */
function tag(name, className = "", content = []) {
  const element = document.createElement(name);
  if (className) element.className = className;
  element.append(...[content].flat());
  return element;
}

/** A chart that redraws itself whenever its width changes. */
export class LineChart {
  /**
   * @param {HTMLElement} root Empty element that receives the chart.
   * @param {object} spec One entry of data/training.json.
   */
  constructor(root, spec) {
    this.spec = spec;
    this.active = -1;
    this.plot = tag("div", "plot");
    this.tip = tag("div", "tip");
    this.tip.hidden = true;
    root.replaceChildren(this.plot, this.table());
    this.plot.tabIndex = 0;
    this.plot.setAttribute("role", "group");
    this.plot.setAttribute("aria-label", `${spec.y.label} by ${spec.x.label.toLowerCase()}`);
    this.listen();
    new ResizeObserver(() => this.draw()).observe(this.plot);
  }

  /** Writes a value the way its axis does. */
  format(value) {
    const { percent, digits = 0 } = this.spec.y;
    return percent ? `${Math.round(100 * value)}%` : value.toFixed(digits);
  }

  /** Horizontal position of a value. */
  x(value) {
    const { ticks } = this.spec.x;
    const share = (value - ticks[0]) / (ticks.at(-1) - ticks[0]);
    return EDGE.left + share * (this.width - EDGE.left - EDGE.right);
  }

  /** Vertical position of a value. */
  y(value) {
    const { ticks } = this.spec.y;
    const share = (value - ticks[0]) / (ticks.at(-1) - ticks[0]);
    return HEIGHT - EDGE.bottom - share * (HEIGHT - EDGE.top - EDGE.bottom);
  }

  /** Reacts to the pointer and to the arrow keys. */
  listen() {
    this.plot.addEventListener("pointermove", (event) => {
      const at = event.clientX - this.plot.getBoundingClientRect().left;
      const gaps = this.spec.points.map(([x]) => Math.abs(this.x(x) - at));
      this.show(gaps.indexOf(Math.min(...gaps)));
    });
    this.plot.addEventListener("pointerleave", () => this.show(-1));
    this.plot.addEventListener("blur", () => this.show(-1));
    this.plot.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const last = this.spec.points.length - 1;
      this.show(this.active < 0 ? last : Math.min(last, Math.max(0, this.active + step)));
    });
  }

  /** Redraws everything for the current width. */
  draw() {
    this.width = this.plot.clientWidth;
    if (!this.width) return;
    const { points, marks = [] } = this.spec;
    const line = points.map(([x, y], i) => `${i ? "L" : "M"}${this.x(x).toFixed(1)} ${this.y(y).toFixed(1)}`);
    this.cross = shape("g", { class: "cross", visibility: "hidden" }, [
      shape("line", { y1: EDGE.top, y2: HEIGHT - EDGE.bottom }), shape("circle", { r: 5 }),
    ]);
    const picture = shape("svg", { viewBox: `0 0 ${this.width} ${HEIGHT}`, height: HEIGHT, "aria-hidden": "true" }, [
      ...this.grid(), ...this.level(), shape("path", { class: "line", d: line.join("") }),
      ...marks.map((mark) => this.mark(mark)), this.cross,
    ]);
    this.plot.replaceChildren(picture, this.tip);
    this.show(-1);
  }

  /** Draws the horizontal grid, both scales and their names. */
  grid() {
    const right = this.width - EDGE.right;
    const spare = this.width < 480 ? 2 : 1;
    const { x, y } = this.spec;
    const rows = y.ticks.flatMap((value) => [
      shape("line", { class: value === y.ticks[0] ? "base" : "rule", x1: EDGE.left, x2: right, y1: this.y(value), y2: this.y(value) }),
      shape("text", { x: EDGE.left - 9, y: this.y(value) + 5, "text-anchor": "end" },
        y.percent ? this.format(value) : String(value)),
    ]);
    const columns = x.ticks.filter((_, i) => i % spare === 0).map((value) =>
      shape("text", { x: this.x(value), y: HEIGHT - EDGE.bottom + 22, "text-anchor": "middle" }, value.toLocaleString("en")));
    return [
      ...rows, ...columns,
      shape("text", { class: "name", x: 0, y: 14 }, y.label),
      shape("text", { class: "name", x: right, y: HEIGHT - 6, "text-anchor": "end" }, x.label),
    ];
  }

  /** Draws a dashed line for comparison. */
  level() {
    if (!this.spec.level) return [];
    const { y, label } = this.spec.level;
    const right = this.width - EDGE.right;
    return [
      shape("line", { class: "level", x1: EDGE.left, x2: right, y1: this.y(y), y2: this.y(y) }),
      shape("text", { x: right, y: this.y(y) - 7, "text-anchor": "end" }, label),
    ];
  }

  /** Draws a named point. */
  mark({ x, y, label, place }) {
    const crowded = this.x(x) > this.width - 110;
    const { dx, dy, anchor } = PLACES[place];
    return shape("g", { class: "mark" }, [
      shape("circle", { cx: this.x(x), cy: this.y(y), r: 6 }),
      shape("text", {
        x: this.x(x) + (crowded ? 6 : dx), y: this.y(y) + dy, "text-anchor": crowded ? "end" : anchor,
      }, label),
    ]);
  }

  /** Moves the crosshair to a point, or hides it for -1. */
  show(index) {
    this.active = index;
    this.tip.hidden = index < 0;
    this.cross.setAttribute("visibility", index < 0 ? "hidden" : "visible");
    if (index < 0) return;
    const [x, y] = this.spec.points[index];
    const [line, dot] = this.cross.children;
    line.setAttribute("x1", this.x(x));
    line.setAttribute("x2", this.x(x));
    dot.setAttribute("cx", this.x(x));
    dot.setAttribute("cy", this.y(y));
    const [title, value] = this.spec.tip.map((text) =>
      text.replace("{x}", x.toLocaleString("en")).replace("{y}", this.format(y)));
    this.tip.replaceChildren(tag("b", "", value), title);
    const half = this.tip.offsetWidth / 2;
    this.tip.style.left = `${Math.min(this.width - half, Math.max(half, this.x(x)))}px`;
    this.tip.style.top = `${Math.max(0, this.y(y) - this.tip.offsetHeight - 14)}px`;
  }

  /** Lists all values for people who prefer or need a table. */
  table() {
    const { x, y, points } = this.spec;
    const heads = [x.label, y.label].map((label) => {
      const cell = tag("th", "", label);
      cell.scope = "col";
      return cell;
    });
    const rows = points.map(([at, value]) =>
      tag("tr", "", [tag("td", "", at.toLocaleString("en")), tag("td", "", this.format(value))]));
    const table = tag("table", "", [tag("thead", "", tag("tr", "", heads)), tag("tbody", "", rows)]);
    return tag("details", "values", [tag("summary", "", "Show all values"), tag("div", "", table)]);
  }
}

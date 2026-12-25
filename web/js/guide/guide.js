/**
 * @file Fills the charts of an explanation page and marks the chapter that is being read.
 */

import { loadJson } from "../shared/load.js";
import { LineChart } from "./linechart.js";

const places = [...document.querySelectorAll("[data-chart]")];
const links = new Map([...document.querySelectorAll(".contents a")].map((link) =>
  [link.getAttribute("href").slice(1), link]));

/** Marks one chapter in the list of contents. */
function markChapter(id) {
  links.forEach((link, chapter) => {
    if (chapter === id) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
}

const watcher = new IntersectionObserver((entries) => {
  const visible = entries.find((entry) => entry.isIntersecting);
  if (visible) markChapter(visible.target.id);
}, { rootMargin: "-22% 0px -70% 0px" });
links.forEach((_, id) => watcher.observe(document.getElementById(id)));

if (places.length > 0) {
  try {
    const charts = await loadJson("data/training.json");
    places.forEach((place) => new LineChart(place, charts[place.dataset.chart]));
  } catch (error) {
    places.forEach((place) => { place.textContent = error.message; });
  }
}

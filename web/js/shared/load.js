/**
 * @file Loads network weights, connects choice buttons and tells when a game has the keyboard.
 */

/** Fetches a JSON file and explains a failure in words. */
export async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} could not be loaded (${response.status})`);
  return response.json();
}

/** Fetches a file of little-endian 32-bit floats. */
export async function loadWeights(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} could not be loaded (${response.status})`);
  return new Float32Array(await response.arrayBuffer());
}

/**
 * Makes a group of buttons act like one choice.
 * @param {HTMLElement} group Element holding buttons with a data-value.
 * @param {(value: string) => void} onChange Called with the value of the pressed button.
 */
export function connectChoices(group, onChange) {
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-value]");
    if (!button) return;
    for (const other of group.querySelectorAll("button")) {
      other.setAttribute("aria-pressed", String(other === button));
    }
    onChange(button.dataset.value);
  });
}

/** Lets the keys 1 to 4 press the stage buttons, as in the desktop versions. */
export function connectStageKeys(group) {
  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    group.querySelector(`button[data-value="${CSS.escape(event.key)}"]`)?.click();
  });
}

/** Tells whether the middle of an arena is on screen. Below it, the arrow keys scroll the page. */
export function isOnScreen(arena) {
  const { top, bottom } = arena.getBoundingClientRect();
  const middle = (top + bottom) / 2;
  return middle > 0 && middle < window.innerHeight;
}

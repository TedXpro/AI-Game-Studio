/**
 * @file Turns the engine's names for goals and actions into plain words.
 */

/** Turns names like "TakeCover -> FireFromCover" into "Take cover, then fire from cover". */
export function toWords(text) {
  const plain = text.replaceAll(" -> ", ", then ").replace(/(?<=[a-z])([A-Z])/g, " $1").toLowerCase();
  return plain.charAt(0).toUpperCase() + plain.slice(1);
}

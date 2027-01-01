/**
 * @file Checks the pictures that chat apps and search engines show for each page.
 */

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

const WEB = new URL("../", import.meta.url);
const SITE = "https://tedxpro.github.io/AI-Game-Studio/";

test("every page has its own sharing pictures at an up-to-date address", () => {
  const seen = new Set();
  for (const page of readdirSync(WEB).filter((name) => name.endsWith(".html"))) {
    const html = readFileSync(new URL(page, WEB), "utf8");
    const pictures = [...html.matchAll(/"(https:[^"]+\/img\/share\/[^"]+)"/g)].map((match) => match[1]);
    assert.equal(pictures.length, 2, `${page} needs a wide and a square picture`);
    for (const address of pictures) {
      const [path, code] = address.replace(SITE, "").split("?v=");
      const picture = readFileSync(new URL(path, WEB));
      assert.equal(createHash("sha256").update(picture).digest("hex").slice(0, 8), code, `${page} has an old code for ${path}`);
      assert.ok(picture.length < 300_000, `${path} is too large for WhatsApp`);
      assert.ok(!seen.has(path), `${path} is used twice`);
      seen.add(path);
    }
  }
});

/**
 * @file Checks the studio's code standards for the browser versions.
 */

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

const WEB = new URL("../", import.meta.url);

test("scripts are short, documented and free of inline comments", () => {
  const files = readdirSync(new URL("js/", WEB), { recursive: true })
    .filter((name) => name.endsWith(".js"));
  assert.ok(files.length >= 15);
  for (const name of files) {
    const source = readFileSync(new URL(`js/${name.replaceAll("\\", "/")}`, WEB), "utf8").replaceAll("\r\n", "\n");
    assert.ok(source.split("\n").length <= 251, `${name} is longer than 250 lines`);
    assert.ok(source.startsWith("/**\n * @file"), `${name} has no file description`);
    assert.doesNotMatch(source, /(^|\s)\/\/ /m, `${name} contains an inline comment`);
  }
});

test("pages only link to files that exist", () => {
  const pages = readdirSync(WEB).filter((name) => name.endsWith(".html"));
  assert.ok(pages.length >= 5);
  for (const page of pages) {
    const html = readFileSync(new URL(page, WEB), "utf8");
    for (const [, path] of html.matchAll(/(?:href|src)="(?!https?:|data:|#)([^"]+)"/g)) {
      assert.ok(readFileSync(new URL(path, WEB)).length > 0, `${page} links to ${path}`);
    }
  }
});

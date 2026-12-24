import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ENTRY_MAX_CHARS, entryText, recordLandings, renderChangelog, withLandings } from "./index.ts";

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "changelog-"));
});
afterEach(() => rm(root, { recursive: true, force: true }));

const landing = (title: string, text = "- does it") => ({ title, text, origin: "Interactive session" });
const headings = (markdown: string) => markdown.split("\n").filter((line) => /^#{1,2} /.test(line));

test("the file gets a day heading once and its landings newest first", () => {
  const first = withLandings(null, [landing("feat: a"), landing("feat: b")], new Date(2026, 11, 23, 9));
  const second = withLandings(first, [landing("fix: c")], new Date(2026, 11, 23, 18));
  const third = withLandings(second, [landing("fix: d")], new Date(2026, 11, 24, 1));
  expect(headings(third)).toEqual(["# 2026-12-24", "## fix: d", "# 2026-12-23", "## fix: c", "## feat: b", "## feat: a"]);
  expect(third.match(/<!--/g)).toHaveLength(1);
});

test("a changelog somebody else wrote is refused", () => {
  expect(() => withLandings("# Changelog\n\n## 1.0\n", [landing("feat: a")])).toThrow("not written by the changelog");
  expect(() => withLandings("", [landing("feat: a")])).toThrow("not written by the changelog");
});

test.each([
  ["headings of the changelog's levels are demoted", "# Big\n## Two\n### Three", "### Big\n### Two\n### Three"],
  ["code keeps its lines", "```sh\n# comment\n```", "```sh\n# comment\n```"],
  ["an open fold is closed", "<details><summary>x</summary>\n\n- a", "<details><summary>x</summary>\n\n- a\n\n</details>"],
  ["an open fence is closed", "```mermaid\ngraph LR", "```mermaid\ngraph LR\n```"],
  ["tags in inline code count as text", "- use `<details>` and `<!--`", "- use `<details>` and `<!--`"],
  ["a comment shows as text", "- a <!-- open", "- a &lt;!-- open"],
  ["an overlong text is dropped", "x".repeat(ENTRY_MAX_CHARS + 1), ""],
])("%s", (_name, raw, expected) => {
  expect(entryText(raw)).toBe(expected);
});

test("the log renders its newest landings with their commits", async () => {
  expect(await renderChangelog("repo", 10, { root })).toBe("");
  await recordLandings("repo", [{ ...landing("feat: a"), commit: "a".repeat(40) }], { root });
  await recordLandings("repo", [{ ...landing("feat: b", ""), commit: "b".repeat(40) }], { root });
  const rendered = await renderChangelog("repo", 10, { root });
  expect(headings(rendered).slice(1)).toEqual(["## feat: b", "## feat: a"]);
  expect(rendered).toContain("*Interactive session · `aaaaaaaa`*");
  expect(headings(await renderChangelog("repo", 1, { root })).slice(1)).toEqual(["## feat: b"]);
});

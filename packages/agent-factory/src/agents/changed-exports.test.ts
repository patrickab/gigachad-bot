/** The users and tests of a diff's changed exports (`changed-exports.ts`), from a real repository. */
import { expect, test } from "bun:test";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { withChangedExports } from "./changed-exports.ts";
import { git } from "../base/base-test-kit.ts";
import { treeDiff } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";

useCoreFixture();

const VIEWS = { inputs: { mapIndex: "INDEX", mapViews: "VIEWS\n" }, delivered: [] };

/** Writes `files` (null: deletes) and commits them. */
function commitFiles(repo: string, files: Record<string, string | null>): string {
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(dirname(join(repo, path)), { recursive: true });
    if (text === null) rmSync(join(repo, path));
    else writeFileSync(join(repo, path), text);
  }
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "files");
  return git(repo, "rev-parse", "HEAD");
}

const importing = (name: string, from: string) => `import { ${name} } from "${from}";\n${name}();\n`;
const LINES = {
  edited: ["export function edited() {", "  return 1;", "}"],
  untouched: ["export function untouched() {", "  return 1;", "}"],
  grown: ["export function grown() {", "  return 1;", "}"],
  removed: ["export function removed() {}"],
};
const textOf = (...blocks: string[][]) => `${blocks.map((block) => block.join("\n")).join("\n\n")}\n`;

const BASE_FILES = {
  "src/lib.ts": textOf(LINES.edited, LINES.untouched, LINES.grown, LINES.removed),
  "src/gone.ts": "export function gone() {}\n",
  "src/unused.ts": "export function unused() {}\n",
  "src/edited-user.ts": importing("edited", "./lib.ts"),
  "src/edited-in-diff.ts": importing("edited", "./lib.ts"),
  "src/untouched-user.ts": importing("untouched", "./lib.ts"),
  "src/lib.test.ts": importing("grown", "./lib.ts"),
  "src/removed-user.ts": importing("removed", "./lib.ts"),
  "src/gone-user.ts": importing("gone", "./gone.ts"),
};

test("changed and removed exports are named with their users and tests outside the diff, all else is left out", async () => {
  const repo = makeRepo();
  const base = commitFiles(repo, BASE_FILES);
  const edited = LINES.edited.with(1, "  return 2;");
  const grown = LINES.grown.toSpliced(1, 0, "  const added = 1;");
  commitFiles(repo, {
    "src/lib.ts": textOf(edited, LINES.untouched, ["export function fresh() {}"], grown),
    "src/gone.ts": null,
    "src/unused.ts": "export function unused(count: number) {}\n",
    "src/edited-in-diff.ts": `${importing("edited", "./lib.ts")}edited();\n`,
  });

  const map = await withChangedExports(VIEWS, repo, await treeDiff(runCommand, repo, base, "HEAD"));

  const [views, usages = ""] = map.inputs.mapViews!.split("## Users and tests of changed exports");
  expect(views).toBe("VIEWS\n\n");
  const blocks = usages.split(/^(?=\S+:\d+$)/m).slice(1).map((block) => block.split("\n").slice(0, 3).join("\n"));
  expect(blocks).toEqual([
    "gone:1\n  production: src/gone-user.ts\n  tests: none found",
    "edited:1\n  production: src/edited-user.ts\n  tests: none found",
    "grown:9\n  production: none found\n  tests: src/lib.test.ts",
    "removed:13\n  production: src/removed-user.ts\n  tests: none found",
  ]);
  for (const absent of ["untouched", "fresh", "unused", "edited-in-diff"]) expect(usages).not.toContain(absent);
  expect(map.delivered).toEqual(["src/gone.ts", "src/lib.ts"].map((path) => ({ target: "file", path, level: "usage", state: null })));
});

test("a diff without a changed export used outside it leaves the map as it is", async () => {
  const repo = makeRepo();
  const base = commitFiles(repo, BASE_FILES);
  commitFiles(repo, { "src/lib.ts": `${BASE_FILES["src/lib.ts"]}\nexport function fresh() {}\n` });

  expect(await withChangedExports(VIEWS, repo, await treeDiff(runCommand, repo, base, "HEAD"))).toEqual(VIEWS);
});

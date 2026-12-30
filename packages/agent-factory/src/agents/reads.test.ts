/** The paths of `reads`: which count as new in a commit, and which lists are refused. */
import { afterAll, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { git, GIT_ENV } from "../base/base-test-kit.ts";
import { newPathsOf, requireReads } from "./reads.ts";

Object.assign(process.env, GIT_ENV);
const repo = mkdtempSync(join(tmpdir(), "reads-"));
afterAll(() => rmSync(repo, { recursive: true, force: true }));
git(repo, "init", "--quiet");
mkdirSync(join(repo, "src/lib"), { recursive: true });
writeFileSync(join(repo, "src/lib/queue.ts"), "");
writeFileSync(join(repo, "src/lib/queue.test.ts"), "");
git(repo, "add", ".");
git(repo, "commit", "--quiet", "-m", "files");

test("newPathsOf names only the paths the commit does not hold", async () => {
  const held = ["src/lib/queue.ts", "src/lib", "src/lib/", "src/", "./", "src/lib/queue.test.ts"];
  const mistyped = ["src/lib/qeue.ts", "src/lbi/"];

  expect(await newPathsOf(repo, "HEAD", [...held, ...mistyped, ...mistyped])).toEqual(mistyped);
});

test.each([
  ["blank", [{ path: "src/" }, { path: " " }]],
  ["repeated", [{ path: "src/" }, { path: "src/", full: true }]],
])("requireReads refuses a %s path", (_case, reads) => {
  expect(() => requireReads(reads, "tasks[0].reads")).toThrow(expect.objectContaining({ code: "invalid" }));
});

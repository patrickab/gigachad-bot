/** `@` file candidates leave out rendered map pages and repomix output, in git and walk mode. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { listFiles } from "../src/host/local/files.ts";

const FILES = [
  ".docs/map/src/app.md",
  ".docs/module-map.md",
  "repomix-output.xml",
  "sub/repomix-output-1.md",
  "src/app.ts",
  "docs/map/notes.md",
];
const KEPT = [".docs/module-map.md", "docs/map/notes.md", "src/app.ts"];

let root: string;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-host-files-"));
  for (const file of FILES) {
    await mkdir(dirname(join(root, file)), { recursive: true });
    await writeFile(join(root, file), "x");
  }
});
afterEach(() => rm(root, { recursive: true, force: true }));

test("git repo leaves out generated files", async () => {
  Bun.spawnSync(["git", "init", "-q"], { cwd: root });
  expect((await listFiles(root)).sort()).toEqual(KEPT);
});

test("plain directory leaves out generated files", async () => {
  // The walk skips hidden dirs, so `.docs` files are absent there anyway.
  expect((await listFiles(root)).sort()).toEqual(KEPT.filter((file) => !file.startsWith(".")));
});

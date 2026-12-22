/** Tests of the command `repo-map render <name or path> [--out <dir>]` run as a process with its own store root. */
import { afterEach, expect, test } from "bun:test";
import { existsSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { resolveStore } from "../index.ts";
import { renderMap } from "../render/render.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";

afterEach(cleanUpTestWorld);

const CLI_PATH = join(import.meta.dir, "..", "cli.ts");
const EXIT_SUCCESS = 0;
const EXIT_FAILURE = 1;
const EXIT_USAGE = 2;
const EXPECTED_PAGES = ["map/README.md.md", "map/ts.md", "map/ts/a.ts.md", "module-map.md"];

function createCommittedRepository(): string {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  commitAll(repository, "initial");
  return repository;
}

function runCommand(args: readonly string[], cwd: string, root: string): { exitCode: number; stdout: string; stderr: string } {
  const result = Bun.spawnSync(["bun", CLI_PATH, "render", ...args], { cwd, env: { ...process.env, MEMORY_STORE_ROOT: root } });
  return { exitCode: result.exitCode ?? -1, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

/** Every file under `directory`, relative to it, POSIX, sorted. */
function filesUnder(directory: string): string[] {
  const entries = readdirSync(directory, { recursive: true, withFileTypes: true });
  const files = entries.filter((entry) => entry.isFile());
  return files.map((entry) => join(entry.parentPath, entry.name).slice(directory.length + 1)).sort();
}

function writtenLinesOf(paths: readonly string[]): string {
  return paths.map((path) => `written ${path}\n`).join("");
}

test("by path: the pages land in the repository's .docs and stdout names every written file", () => {
  const repository = createCommittedRepository();
  const result = runCommand([repository], createTemporaryDirectory(), createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(repository, ".docs"))).toEqual(EXPECTED_PAGES);
  expect(result.stdout).toBe(writtenLinesOf(EXPECTED_PAGES));
  expect(result.stderr).toBe("");
});

test("a file with a syntax error is counted on stderr and leaves stdout's lines as they are", async () => {
  const repository = createCommittedRepository();
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = (;\n");
  commitAll(repository, "broken");
  const result = runCommand([repository], createTemporaryDirectory(), createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe(writtenLinesOf(EXPECTED_PAGES));
  expect(result.stderr).toBe("1 files parsed with errors:\n  ts/a.ts\n");

  const renderResult = await renderMap(repository, { root: createTemporaryDirectory(), out: createTemporaryDirectory() });
  expect(renderResult.parseErrorFileCount).toBe(1);
  expect(renderResult.parseErrorFiles).toEqual(["ts/a.ts"]);
});

test("by a known name from another working directory", async () => {
  const root = createTemporaryDirectory();
  const repository = createCommittedRepository();
  const { store } = await resolveStore(repository, { root });
  const result = runCommand([store], createTemporaryDirectory(), root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(repository, ".docs"))).toEqual(EXPECTED_PAGES);
});

test("--out relative to the current directory receives the pages", () => {
  const repository = createCommittedRepository();
  const workingDirectory = createTemporaryDirectory();
  const result = runCommand([repository, "--out", "rendered"], workingDirectory, createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(workingDirectory, "rendered"))).toEqual(EXPECTED_PAGES);
  expect(existsSync(join(repository, ".docs"))).toBe(false);
});

test("a second run names no written file", () => {
  const repository = createCommittedRepository();
  const root = createTemporaryDirectory();
  runCommand([repository], repository, root);
  const result = runCommand([repository], repository, root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe("");
});

test.each([
  { name: "no argument", args: (): string[] => [] },
  { name: "two arguments", args: (repository: string): string[] => [repository, repository] },
  { name: "an unknown flag", args: (repository: string): string[] => [repository, "--force"] },
  { name: "--out without value", args: (repository: string): string[] => [repository, "--out"] },
])("$name exits 2 and writes nothing", ({ args }) => {
  const repository = createCommittedRepository();
  const result = runCommand(args(repository), repository, createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stdout).toBe("");
  expect(existsSync(join(repository, ".docs"))).toBe(false);
});

test("an unknown name exits 1 with the reason on stderr and nothing on stdout", () => {
  const result = runCommand(["no-such-repository"], createTemporaryDirectory(), createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stderr).toStartWith("repo-map: ");
  expect(result.stdout).toBe("");
});

test("a file deleted between two runs is named as removed", () => {
  const repository = createCommittedRepository();
  const root = createTemporaryDirectory();
  runCommand([repository], repository, root);
  rmSync(join(repository, "ts/a.ts"));
  Bun.spawnSync(["git", "add", "-A"], { cwd: repository });
  const result = runCommand([repository], repository, root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toContain("removed map/ts/a.ts.md\n");
});

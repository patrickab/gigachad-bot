import { afterEach, expect, test } from "bun:test";
import { existsSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { resolveStore } from "../index.ts";
import { renderMap } from "../render/render.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { runCommandInProcess, runCommandProcess, type CommandRun } from "./test-support.ts";

afterEach(cleanUpTestWorld);

const EXIT_SUCCESS = 0;
const EXIT_FAILURE = 1;
const EXIT_USAGE = 2;
const EXPECTED_PAGES = ["map/README.md.md", "map/ts.md", "map/ts/a.ts.md", "module-map.md"];

function createTestRepository(): string {
  return createCommittedRepository({
    "README.md": "# Readme\n",
    "ts/a.ts": "/** Alpha module. */\nexport const a = 1;\n",
  }).repositoryDir;
}

function runCommand(args: readonly string[], cwd: string, root: string): Promise<CommandRun> {
  return runCommandInProcess(["render", ...args], cwd, { MEMORY_STORE_ROOT: root });
}

function filesUnder(directory: string): string[] {
  const entries = readdirSync(directory, { recursive: true, withFileTypes: true });
  const files = entries.filter((entry) => entry.isFile());
  return files.map((entry) => join(entry.parentPath, entry.name).slice(directory.length + 1)).sort();
}

function writtenLinesOf(paths: readonly string[]): string {
  return paths.map((path) => `written ${path}\n`).join("");
}

test("by path: the pages land in the repository's .docs and stdout names every written file", () => {
  const repository = createTestRepository();
  const result = runCommandProcess(["render", repository], createTemporaryDirectory(), { MEMORY_STORE_ROOT: createTemporaryDirectory() });
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(repository, ".docs"))).toEqual(EXPECTED_PAGES);
  expect(result.stdout).toBe(writtenLinesOf(EXPECTED_PAGES));
  expect(result.stderr).toBe("");
});

test("a file with a syntax error is counted on stderr and leaves stdout's lines as they are", async () => {
  const repository = createTestRepository();
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = (;\n");
  commitAll(repository, "broken");
  const result = await runCommand([repository], createTemporaryDirectory(), createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe(writtenLinesOf(EXPECTED_PAGES));
  expect(result.stderr).toBe("1 files parsed with errors:\n  ts/a.ts\n");

  const renderResult = await renderMap(repository, { root: createTemporaryDirectory(), out: createTemporaryDirectory() });
  expect(renderResult.parseErrorFileCount).toBe(1);
  expect(renderResult.parseErrorFiles).toEqual(["ts/a.ts"]);
});

test("by a known name from another working directory", async () => {
  const root = createTemporaryDirectory();
  const repository = createTestRepository();
  const { store } = await resolveStore(repository, { root });
  const result = await runCommand([store], createTemporaryDirectory(), root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(repository, ".docs"))).toEqual(EXPECTED_PAGES);
});

test("--out relative to the current directory receives the pages", async () => {
  const repository = createTestRepository();
  const workingDirectory = createTemporaryDirectory();
  const result = await runCommand([repository, "--out", "rendered"], workingDirectory, createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(filesUnder(join(workingDirectory, "rendered"))).toEqual(EXPECTED_PAGES);
  expect(existsSync(join(repository, ".docs"))).toBe(false);
});

test("a second run names no written file", async () => {
  const repository = createTestRepository();
  const root = createTemporaryDirectory();
  await runCommand([repository], repository, root);
  const result = await runCommand([repository], repository, root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe("");
});

test.each([
  { name: "no argument", args: (): string[] => [], culprit: "got 0" },
  { name: "two arguments", args: (repository: string): string[] => [repository, repository], culprit: "got 2" },
  { name: "an unknown flag", args: (repository: string): string[] => [repository, "--force"], culprit: "--force" },
  { name: "--out without value", args: (repository: string): string[] => [repository, "--out"], culprit: "--out" },
  { name: "--out followed by a flag", args: (repository: string): string[] => [repository, "--out", "--x"], culprit: "--out" },
  { name: "--out to a lone dash", args: (repository: string): string[] => [repository, "--out", "-"], culprit: '"-"' },
])("$name exits 2 and writes nothing", async ({ args, culprit }) => {
  const repository = createTestRepository();
  const result = await runCommand(args(repository), repository, createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stderr).toContain(culprit);
  expect(result.stderr).toContain("\nusage: repo-map render");
  expect(result.stdout).toBe("");
  expect(existsSync(join(repository, ".docs"))).toBe(false);
});

test("an unknown name exits 1 with the reason on stderr and nothing on stdout", async () => {
  const result = await runCommand(["no-such-repository"], createTemporaryDirectory(), createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stderr).toStartWith("repo-map: ");
  expect(result.stdout).toBe("");
});

test("a file deleted between two runs is named as removed", async () => {
  const repository = createTestRepository();
  const root = createTemporaryDirectory();
  await runCommand([repository], repository, root);
  rmSync(join(repository, "ts/a.ts"));
  git(repository, "add", "-A");
  const result = await runCommand([repository], repository, root);
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toContain("removed map/ts/a.ts.md\n");
});

/** Tests of the command `repo-map affected-tests`, run as a process the way the factory's gate runs it. */
import { afterEach, expect, test } from "bun:test";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";

afterEach(cleanUpTestWorld);

const CLI_PATH = join(import.meta.dir, "..", "cli.ts");
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

function createCommittedRepository(): string {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "export const a = 1;\n");
  writeRepositoryFile(repository, "ts/b.test.ts", 'import { a } from "./a.ts";\nvoid a;\n');
  writeRepositoryFile(repository, "ts/a.test.ts", 'import { a } from "./a.ts";\nvoid a;\n');
  writeRepositoryFile(repository, "config.yaml", "a: 1\n");
  commitAll(repository, "initial");
  return repository;
}

function runCommand(args: readonly string[], root: string): { exitCode: number; stdout: string; stderr: string } {
  const result = Bun.spawnSync(["bun", CLI_PATH, "affected-tests", ...args], {
    cwd: createTemporaryDirectory(),
    env: { ...process.env, MEMORY_STORE_ROOT: root },
  });
  return { exitCode: result.exitCode ?? -1, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

test.each([
  ["a list: one sorted path per line", ["ts/a.ts"], "ts/a.test.ts\nts/b.test.ts\n"],
  ["no affected test: empty", ["README.md"], ""],
  ["all: the word, then the reason", ["config.yaml"], expect.stringMatching(/^all\nconfig\.yaml: .+\n$/)],
])("text, %s", (_case, changedPaths, expectedStdout) => {
  const repository = createCommittedRepository();
  const result = runCommand([repository, ...changedPaths], createTemporaryDirectory());
  expect(result).toEqual({ exitCode: EXIT_SUCCESS, stdout: expectedStdout as string, stderr: "" });
});

test.each([
  ["a list", ["ts/a.ts"], { all: false, reason: null, tests: ["ts/a.test.ts", "ts/b.test.ts"] }],
  ["all", ["config.yaml"], { all: true, reason: expect.stringMatching(/^config\.yaml: /), tests: [] }],
])("json, %s: one line, the object", (_case, changedPaths, expectedAnswer) => {
  const repository = createCommittedRepository();
  const result = runCommand(["--format", "json", repository, ...changedPaths], createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stderr).toBe("");
  expect(result.stdout.endsWith("\n")).toBe(true);
  expect(result.stdout.trimEnd().includes("\n")).toBe(false);
  expect(JSON.parse(result.stdout)).toEqual(expectedAnswer);
});

test("--base: the working tree's changes since the commit", () => {
  const repository = createCommittedRepository();
  writeRepositoryFile(repository, "ts/a.ts", "export const a = 2;\n");
  const result = runCommand([repository, "--base", "HEAD"], createTemporaryDirectory());
  expect(result).toEqual({ exitCode: EXIT_SUCCESS, stdout: "ts/a.test.ts\nts/b.test.ts\n", stderr: "" });
});

test.each([
  ["no repository argument", []],
  ["neither --base nor a changed path", ["<repository>"]],
  ["an unknown flag", ["<repository>", "--unknown", "ts/a.ts"]],
  ["an unknown format", ["<repository>", "--format", "xml", "ts/a.ts"]],
  ["a flag without its value", ["<repository>", "ts/a.ts", "--base"]],
])("usage error, %s: exit 2, nothing on stdout", (_case, args) => {
  const repository = createCommittedRepository();
  const root = createTemporaryDirectory();
  const result = runCommand(args.map((arg) => (arg === "<repository>" ? repository : arg)), root);
  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stdout).toBe("");
  expect(result.stderr).toStartWith("usage: repo-map affected-tests");
  expect(readdirSync(root)).toEqual([]);
});

test("the store root holds nothing but the checkout record and the parse cache afterwards", () => {
  const repository = createCommittedRepository();
  const root = createTemporaryDirectory();
  expect(runCommand([repository, "ts/a.ts"], root).exitCode).toBe(EXIT_SUCCESS);
  const storeNames = readdirSync(root);
  expect(storeNames).toHaveLength(1);
  const storeEntries = readdirSync(join(root, storeNames[0]!)).sort();
  expect(storeEntries).toEqual([".repo-map-cache", ".repo-map-checkout.json"]);
});

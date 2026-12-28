import { afterEach, expect, test } from "bun:test";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { runCommandInProcess, runCommandProcess, type CommandRun } from "./test-support.ts";

afterEach(cleanUpTestWorld);

const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

function createTestRepository(): string {
  return createCommittedRepository({
    "README.md": "# Readme\n",
    "ts/a.ts": "export const a = 1;\n",
    "ts/b.test.ts": 'import { a } from "./a.ts";\nvoid a;\n',
    "ts/a.test.ts": 'import { a } from "./a.ts";\nvoid a;\n',
    "config.yaml": "a: 1\n",
  }).repositoryDir;
}

function runCommand(args: readonly string[], root: string): Promise<CommandRun> {
  return runCommandInProcess(["affected-tests", ...args], createTemporaryDirectory(), { MEMORY_STORE_ROOT: root });
}

test("run as a process, the command prints the affected tests and nothing else", () => {
  const args = ["affected-tests", createTestRepository(), "ts/a.ts"];
  const result = runCommandProcess(args, createTemporaryDirectory(), { MEMORY_STORE_ROOT: createTemporaryDirectory() });
  expect(result).toEqual({ exitCode: EXIT_SUCCESS, stdout: "ts/a.test.ts\nts/b.test.ts\n", stderr: "" });
});

test.each([
  ["no affected test: empty", ["README.md"], ""],
  ["all: the word, then the reason", ["config.yaml"], expect.stringMatching(/^all\nconfig\.yaml: .+\n$/)],
])("text, %s", async (_case, changedPaths, expectedStdout) => {
  const repository = createTestRepository();
  const result = await runCommand([repository, ...changedPaths], createTemporaryDirectory());
  expect(result).toEqual({ exitCode: EXIT_SUCCESS, stdout: expectedStdout as string, stderr: "" });
});

test.each([
  ["a list", ["ts/a.ts"], { all: false, reason: null, tests: ["ts/a.test.ts", "ts/b.test.ts"] }],
  ["all", ["config.yaml"], { all: true, reason: expect.stringMatching(/^config\.yaml: /), tests: [] }],
])("json, %s: one line, the object", async (_case, changedPaths, expectedAnswer) => {
  const repository = createTestRepository();
  const result = await runCommand(["--format", "json", repository, ...changedPaths], createTemporaryDirectory());
  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stderr).toBe("");
  expect(result.stdout.endsWith("\n")).toBe(true);
  expect(result.stdout.trimEnd().includes("\n")).toBe(false);
  expect(JSON.parse(result.stdout)).toEqual(expectedAnswer);
});

test("--base: the working tree's changes since the commit", async () => {
  const repository = createTestRepository();
  writeRepositoryFile(repository, "ts/a.ts", "export const a = 2;\n");
  const result = await runCommand([repository, "--base", "HEAD"], createTemporaryDirectory());
  expect(result).toEqual({ exitCode: EXIT_SUCCESS, stdout: "ts/a.test.ts\nts/b.test.ts\n", stderr: "" });
});

test.each([
  ["no repository argument", [], "expected a repository"],
  ["neither --base nor a changed path", ["<repository>"], "--base or a changed path"],
  ["an unknown flag", ["<repository>", "--unknown", "ts/a.ts"], "--unknown"],
  ["an unknown format", ["<repository>", "--format", "xml", "ts/a.ts"], "xml"],
  ["a flag without its value", ["<repository>", "ts/a.ts", "--base"], "--base"],
  ["a flag followed by a flag", ["<repository>", "--base", "--format", "json"], "--base"],
  ["a lone dash", ["<repository>", "-"], '"-"'],
])("usage error, %s: exit 2, nothing on stdout", async (_case, args, culprit) => {
  const repository = createTestRepository();
  const root = createTemporaryDirectory();
  const result = await runCommand(args.map((arg) => (arg === "<repository>" ? repository : arg)), root);
  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stdout).toBe("");
  expect(result.stderr).toContain(culprit);
  expect(result.stderr).toContain("\nusage: repo-map affected-tests");
  expect(readdirSync(root)).toEqual([]);
});

test("the store root holds nothing but the checkout record and the parse cache afterwards", async () => {
  const repository = createTestRepository();
  const root = createTemporaryDirectory();
  expect((await runCommand([repository, "ts/a.ts"], root)).exitCode).toBe(EXIT_SUCCESS);
  const storeNames = readdirSync(root);
  expect(storeNames).toHaveLength(1);
  const storeEntries = readdirSync(join(root, storeNames[0]!)).sort();
  expect(storeEntries).toEqual([".repo-map-cache", ".repo-map-checkout.json"]);
});

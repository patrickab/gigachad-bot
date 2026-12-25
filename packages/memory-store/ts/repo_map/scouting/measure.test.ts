/**
 * Tests of ./measure.ts: tree parsing on text, measuring with a fake `repomix`.
 *
 * - The fake `repomix` goes first on PATH; the real one never runs
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { measureTokens, parseTokenCountTree } from "./measure.ts";

const ESC = "\x1b";

/** The contract's verified Repomix 1.19.0 tree, wrapped in spinner lines, ANSI escapes and the next section. */
const REPOMIX_STDOUT = [
  `\r${ESC}[K${ESC}[?25l⠋ Generating output...`,
  `${ESC}[?25h`,
  "",
  "🔢 Token Count Tree:",
  "────────────────────",
  `├── ${ESC}[1mDECISIONS.md${ESC}[22m (15,576 tokens)`,
  "├── package.json (111 tokens)",
  "└── ts/ (48,907 tokens)",
  "    ├── index.ts (79 tokens)",
  "    ├── cli/ (3,774 tokens)",
  "    │   └── main.ts (1,618 tokens)",
  "    └── util.ts (2,010 tokens)",
  "",
  "🔎 Security Check:",
  "──────────────────",
  "├── not/a-file.ts (1 tokens)",
  "",
].join("\n");

const temporaryDirectories: string[] = [];
let originalPath: string | undefined;

function createTemporaryDirectory(prefix: string): string {
  const directory = mkdtempSync(join(tmpdir(), prefix));
  temporaryDirectories.push(directory);
  return directory;
}

function git(repositoryDir: string, ...args: string[]): void {
  const result = Bun.spawnSync(["git", ...args], { cwd: repositoryDir });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
}

function createRepository(): string {
  const repositoryDir = createTemporaryDirectory("repo-map-scouting-measure-repo-");
  git(repositoryDir, "init", "-q");
  git(repositoryDir, "config", "user.name", "Test");
  git(repositoryDir, "config", "user.email", "test@example.com");
  return repositoryDir;
}

/** Puts a `repomix` first on PATH that prints `stdout`, writes `stderr` and exits with `exitCode`. */
function installFakeRepomix(stdout: string, stderr: string, exitCode: number): void {
  const binDirectory = createTemporaryDirectory("repo-map-scouting-measure-bin-");
  writeFileSync(join(binDirectory, "stdout.txt"), stdout);
  writeFileSync(join(binDirectory, "stderr.txt"), stderr);
  const script = [
    "#!/bin/sh",
    "cat > /dev/null",
    // write the --output file like Repomix does, so a missing --output lands in the working directory
    'while [ $# -gt 0 ]; do if [ "$1" = --output ]; then echo packed > "$2"; fi; shift; done',
    `cat '${join(binDirectory, "stdout.txt")}'`,
    `cat '${join(binDirectory, "stderr.txt")}' >&2`,
    `exit ${exitCode}`,
  ].join("\n");
  const scriptPath = join(binDirectory, "repomix");
  writeFileSync(scriptPath, `${script}\n`);
  chmodSync(scriptPath, 0o755);
  process.env.PATH = `${binDirectory}:${originalPath}`;
}

beforeEach(() => {
  originalPath = process.env.PATH;
});

afterEach(() => {
  process.env.PATH = originalPath;
  for (const directory of temporaryDirectories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

test("parseTokenCountTree gives the tree's files with full paths and counts, ignoring the output around it", () => {
  expect(parseTokenCountTree(REPOMIX_STDOUT)).toEqual([
    { path: "DECISIONS.md", tokens: 15_576 },
    { path: "package.json", tokens: 111 },
    { path: "ts/index.ts", tokens: 79 },
    { path: "ts/cli/main.ts", tokens: 1_618 },
    { path: "ts/util.ts", tokens: 2_010 },
  ]);
});

test("parseTokenCountTree gives no files when Repomix packed none of the paths", () => {
  expect(parseTokenCountTree("🔢 Token Count Tree:\n────\nNo files found.\n\n🔎 Security Check:\n")).toEqual([]);
});

test("measureTokens reports the measured candidates sorted and a candidate missing from the tree as skipped", async () => {
  installFakeRepomix(REPOMIX_STDOUT, "", 0);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-scouting-measure-work-");
  const candidates = ["ts/util.ts", "ts/index.ts", "ts/cli/main.ts", "logo.png", "package.json", "DECISIONS.md"];

  const measurement = await measureTokens(repositoryDir, candidates, workDirectory);

  expect(measurement).toEqual({
    files: [
      { path: "DECISIONS.md", tokens: 15_576 },
      { path: "package.json", tokens: 111 },
      { path: "ts/cli/main.ts", tokens: 1_618 },
      { path: "ts/index.ts", tokens: 79 },
      { path: "ts/util.ts", tokens: 2_010 },
    ],
    skipped: ["logo.png"],
    tooLarge: [],
  });
});

test("measureTokens keeps a file no scout could read whole out of the files to group", async () => {
  installFakeRepomix(REPOMIX_STDOUT.replace("111 tokens", "100,001 tokens"), "", 0);
  const workDirectory = createTemporaryDirectory("repo-map-scouting-measure-work-");
  const candidates = ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"];

  const measurement = await measureTokens(createRepository(), candidates, workDirectory);

  expect(measurement.tooLarge).toEqual([{ path: "package.json", tokens: 100_001 }]);
  expect(measurement.files.map((file) => file.path)).not.toContain("package.json");
});

test("measureTokens writes Repomix's output file into the work directory, not the repository", async () => {
  installFakeRepomix(REPOMIX_STDOUT, "", 0);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-scouting-measure-work-");

  await measureTokens(repositoryDir, ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"], workDirectory);

  expect(readdirSync(repositoryDir).filter((name) => name !== ".git")).toEqual([]);
  expect(readdirSync(workDirectory)).toHaveLength(1);
});

test("measureTokens fails with Repomix's stderr on a non-zero exit", async () => {
  installFakeRepomix("", "boom: cannot read config", 1);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-scouting-measure-work-");

  const measuring = measureTokens(repositoryDir, ["package.json"], workDirectory);

  await expect(measuring).rejects.toThrow("boom: cannot read config");
});

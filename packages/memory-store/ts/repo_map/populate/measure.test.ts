/**
 * Tests of ./measure.ts: tree parsing on text, candidates through repo-map, measuring with a fake `repomix`.
 *
 * - Each test points MEMORY_STORE_ROOT at a temp directory (memory-store refuses the real root in a test run)
 * - The fake `repomix` goes first on PATH; the real one never runs
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { readNote, readRepository, writeNote } from "../index.ts";
import { measureTokens, parseTokenCountTree, populationCandidates } from "./measure.ts";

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
let originalStoreRoot: string | undefined;

function createTemporaryDirectory(prefix: string): string {
  const directory = mkdtempSync(join(tmpdir(), prefix));
  temporaryDirectories.push(directory);
  return directory;
}

function git(repositoryDir: string, ...args: string[]): void {
  const result = Bun.spawnSync(["git", ...args], { cwd: repositoryDir });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
}

function writeRepositoryFile(repositoryDir: string, path: string, content: string): void {
  const filePath = join(repositoryDir, path);
  mkdirSync(dirname(filePath), { recursive: true });
  writeFileSync(filePath, content);
}

function commitAll(repositoryDir: string): void {
  git(repositoryDir, "add", "-A");
  git(repositoryDir, "commit", "-q", "-m", "change");
}

function createRepository(): string {
  const repositoryDir = createTemporaryDirectory("repo-map-populate-measure-repo-");
  git(repositoryDir, "init", "-q");
  git(repositoryDir, "config", "user.name", "Test");
  git(repositoryDir, "config", "user.email", "test@example.com");
  return repositoryDir;
}

async function noteFile(repositoryDir: string, path: string): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, path);
  if (contentHash === null) throw new Error(`no content hash for ${path}`);
  const note = { summary: `Note of ${path}.`, description: "", consumes: [], provides: [] };
  await writeNote({ repositoryDir, path, contentHash, author: { role: "coder", id: "test" }, ...note });
}

/** Puts a `repomix` first on PATH that prints `stdout`, writes `stderr` and exits with `exitCode`; answers its run marker. */
function installFakeRepomix(stdout: string, stderr: string, exitCode: number): string {
  const binDirectory = createTemporaryDirectory("repo-map-populate-measure-bin-");
  writeFileSync(join(binDirectory, "stdout.txt"), stdout);
  writeFileSync(join(binDirectory, "stderr.txt"), stderr);
  const script = [
    "#!/bin/sh",
    "cat > /dev/null",
    `touch '${join(binDirectory, "ran")}'`,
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
  return join(binDirectory, "ran");
}

beforeEach(() => {
  originalPath = process.env.PATH;
  originalStoreRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory("repo-map-populate-measure-store-");
});

afterEach(() => {
  process.env.PATH = originalPath;
  if (originalStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = originalStoreRoot;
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

test("only unexplored and stale files are candidates: test files and files with a current note are not", async () => {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/unexplored.ts", "export const a = 1;\n");
  writeRepositoryFile(repositoryDir, "src/unexplored.test.ts", "export const t = 1;\n");
  writeRepositoryFile(repositoryDir, "src/current.ts", "export const b = 1;\n");
  writeRepositoryFile(repositoryDir, "src/stale.ts", "export const c = 1;\n");
  commitAll(repositoryDir);
  await noteFile(repositoryDir, "src/current.ts");
  await noteFile(repositoryDir, "src/stale.ts");
  writeRepositoryFile(repositoryDir, "src/stale.ts", "export const c = 2;\n");
  commitAll(repositoryDir);

  const snapshot = await readRepository(repositoryDir);

  expect(populationCandidates(snapshot.files, false)).toEqual(["src/stale.ts", "src/unexplored.ts"]);
});

test("a file with a header comment but no note is a candidate; a file with a current note is not", async () => {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/headed.ts", "/** Headed module. */\nexport const a = 1;\n");
  writeRepositoryFile(repositoryDir, "src/noted.ts", "/** Noted module. */\nexport const b = 1;\n");
  commitAll(repositoryDir);
  await noteFile(repositoryDir, "src/noted.ts");

  const snapshot = await readRepository(repositoryDir);

  expect(snapshot.files.find((file) => file.path === "src/headed.ts")?.status.state).toBe("current");
  expect(populationCandidates(snapshot.files, false)).toEqual(["src/headed.ts"]);
});

test("with rewrite every file of the snapshot is a candidate whatever its state", async () => {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/unexplored.ts", "export const a = 1;\n");
  writeRepositoryFile(repositoryDir, "src/unexplored.test.ts", "export const t = 1;\n");
  writeRepositoryFile(repositoryDir, "src/current.ts", "export const b = 1;\n");
  writeRepositoryFile(repositoryDir, "src/stale.ts", "export const c = 1;\n");
  commitAll(repositoryDir);
  await noteFile(repositoryDir, "src/current.ts");
  await noteFile(repositoryDir, "src/stale.ts");
  writeRepositoryFile(repositoryDir, "src/stale.ts", "export const c = 2;\n");
  commitAll(repositoryDir);

  const snapshot = await readRepository(repositoryDir);

  expect(populationCandidates(snapshot.files, true)).toEqual(["src/current.ts", "src/stale.ts", "src/unexplored.ts"]);
});

test("measureTokens runs the repomix first on the PATH of the moment", async () => {
  const runMarker = installFakeRepomix(REPOMIX_STDOUT, "", 0);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-populate-measure-work-");

  await measureTokens(repositoryDir, ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"], workDirectory);

  expect(existsSync(runMarker)).toBe(true);
});

test("measureTokens reports the measured candidates sorted and a candidate missing from the tree as skipped", async () => {
  installFakeRepomix(REPOMIX_STDOUT, "", 0);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-populate-measure-work-");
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
  const workDirectory = createTemporaryDirectory("repo-map-populate-measure-work-");
  const candidates = ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"];

  const measurement = await measureTokens(createRepository(), candidates, workDirectory);

  expect(measurement.tooLarge).toEqual([{ path: "package.json", tokens: 100_001 }]);
  expect(measurement.files.map((file) => file.path)).not.toContain("package.json");
});

test("measureTokens writes Repomix's output file into the work directory, not the repository", async () => {
  installFakeRepomix(REPOMIX_STDOUT, "", 0);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-populate-measure-work-");

  await measureTokens(repositoryDir, ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"], workDirectory);

  expect(readdirSync(repositoryDir).filter((name) => name !== ".git")).toEqual([]);
  expect(readdirSync(workDirectory)).toHaveLength(1);
});

test("measureTokens fails with Repomix's stderr on a non-zero exit", async () => {
  installFakeRepomix("", "boom: cannot read config", 1);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory("repo-map-populate-measure-work-");

  const measuring = measureTokens(repositoryDir, ["package.json"], workDirectory);

  await expect(measuring).rejects.toThrow("boom: cannot read config");
});

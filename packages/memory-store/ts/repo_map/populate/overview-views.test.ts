/**
 * Tests of ./overview-views.ts: overview need and candidates, view texts and grouping.
 *
 * - Temp git repositories with notes and overviews written through repo-map; MEMORY_STORE_ROOT points at a temp directory
 * - An overview's staleness baseline holds its children's overviews, so a test writes children before their parents
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { readNote, readRepository, repoStoreName, writeNote, writeOverview } from "../index.ts";
import type { NoteText, Overview } from "../index.ts";
import {
  groupDirectories,
  needsOverview,
  predictedOverviewCandidates,
  readDirectoryViewTexts,
  type SizedDirectory,
} from "./overview-views.ts";

const AUTHOR = { role: "coder", id: "test" };

const temporaryDirectories: string[] = [];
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

/** A committed repository holding `files` (path -> content). */
function createRepository(files: Record<string, string>): string {
  const repositoryDir = createTemporaryDirectory("repo-map-populate-overview-views-repo-");
  git(repositoryDir, "init", "-q");
  git(repositoryDir, "config", "user.name", "Test");
  git(repositoryDir, "config", "user.email", "test@example.com");
  for (const [path, content] of Object.entries(files)) writeRepositoryFile(repositoryDir, path, content);
  commitAll(repositoryDir);
  return repositoryDir;
}

async function writeFileNote(repositoryDir: string, path: string, text: NoteText): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, path);
  if (contentHash === null) throw new Error(`no content hash for ${path}`);
  await writeNote({ repositoryDir, path, contentHash, author: AUTHOR, ...text });
}

async function writeStructuredOverview(repositoryDir: string, directory: string, description = `About ${directory}.`): Promise<Overview> {
  const store = await repoStoreName(repositoryDir);
  const parts = { summary: `Summary of "${directory}".`, description };
  const result = await writeOverview({ store, repositoryDir, directory, base: null, author: AUTHOR, parts });
  if (!result.ok) throw new Error(`overview of "${directory}" not written`);
  return result.overview;
}

async function writeProseOverview(repositoryDir: string, directory: string): Promise<void> {
  const store = await repoStoreName(repositoryDir);
  const result = await writeOverview({ store, repositoryDir, directory, base: null, author: AUTHOR, text: "Free prose." });
  if (!result.ok) throw new Error(`overview of "${directory}" not written`);
}

beforeEach(() => {
  originalStoreRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory("repo-map-populate-overview-views-store-");
});

afterEach(() => {
  if (originalStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = originalStoreRoot;
  for (const directory of temporaryDirectories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

test("needsOverview: true without an overview, with free prose or a stale one; false for a current structured one", async () => {
  const repositoryDir = createRepository({
    "missing/a.ts": "export const a = 1;\n",
    "prose/b.ts": "export const b = 1;\n",
    "stale/c.ts": "export const c = 1;\n",
    "current/d.ts": "export const d = 1;\n",
  });
  await writeProseOverview(repositoryDir, "prose");
  await writeStructuredOverview(repositoryDir, "stale");
  await writeStructuredOverview(repositoryDir, "current");
  writeRepositoryFile(repositoryDir, "stale/added.ts", "export const e = 1;\n");
  commitAll(repositoryDir);

  const { directories } = await readRepository(repositoryDir);
  const needByDirectory = Object.fromEntries(directories.map((directory) => [directory.path, needsOverview(directory)]));

  expect(needByDirectory).toMatchObject({ missing: true, prose: true, stale: true, current: false });
});

test("predictedOverviewCandidates: directories needing an overview and their ancestors; every directory under rewrite", async () => {
  const repositoryDir = createRepository({
    "top.ts": "export const top = 1;\n",
    "current/a.ts": "export const a = 1;\n",
    "current/inner/b.ts": "export const b = 1;\n",
    "deep/c.ts": "export const c = 1;\n",
    "deep/a/d.ts": "export const d = 1;\n",
    "deep/a/b/e.ts": "export const e = 1;\n",
  });
  for (const directory of ["current/inner", "current", "deep/a", "deep", ""]) {
    await writeStructuredOverview(repositoryDir, directory);
  }

  const { directories } = await readRepository(repositoryDir);

  expect(predictedOverviewCandidates(directories, false)).toEqual(["", "deep", "deep/a", "deep/a/b"]);
  expect(predictedOverviewCandidates(directories, true)).toEqual(directories.map((directory) => directory.path).sort());
});

test("groupDirectories keeps path order, opens a run before exceeding the target and leaves an oversized directory alone", () => {
  const directories: SizedDirectory[] = [
    { path: "a", tokens: 40 },
    { path: "b", tokens: 50 },
    { path: "c", tokens: 20 },
    { path: "d", tokens: 250 },
    { path: "e", tokens: 10 },
    { path: "f", tokens: 90 },
  ];

  const runs = groupDirectories(directories, 100);

  expect(runs.map((run) => run.map((directory) => directory.path))).toEqual([["a", "b"], ["c"], ["d"], ["e", "f"]]);
  expect(runs.flat()).toEqual(directories);
  expect(groupDirectories([], 100)).toEqual([]);
});

test("a directory's view text holds its files' notes, its subdirectories, its imports and its overview's version", async () => {
  const repositoryDir = createRepository({
    "src/app.ts": 'import { util } from "../lib/util.ts";\nimport { deep } from "./sub/deep.ts";\nexport const app = util + deep;\n',
    "src/sub/deep.ts": "export const deep = 1;\n",
    "lib/util.ts": "export const util = 1;\n",
    "cli/main.ts": 'import { app } from "../src/app.ts";\nconsole.log(app);\n',
  });
  await writeFileNote(repositoryDir, "src/app.ts", {
    summary: "App summary line.",
    description: "App description text.",
    consumes: [],
    provides: ["app: the provided constant"],
    invariants: ["app stays constant"],
    entry: "App entry line.",
  });
  await writeStructuredOverview(repositoryDir, "src/sub", "Sub description text.");
  const sourceOverview = await writeStructuredOverview(repositoryDir, "src");

  const viewTexts = await readDirectoryViewTexts(repositoryDir, ["src"]);
  const sourceViewText = viewTexts.get("src") ?? "";

  const expectedContents = [
    "App summary line.",
    "App description text.",
    "app: the provided constant",
    "App entry line.",
    'Summary of "src/sub".',
    "Sub description text.",
    "Imports from:\n- lib/",
    "Imported by:\n- cli/",
    "- app.ts -> sub/deep.ts",
    "Invariants:\n- app stays constant",
    sourceOverview.version,
  ];
  for (const expectedContent of expectedContents) expect(sourceViewText).toContain(expectedContent);
});

test("readDirectoryViewTexts rejects a path that is no directory of the map, naming it", async () => {
  const repositoryDir = createRepository({ "src/app.ts": "export const app = 1;\n" });

  await expect(readDirectoryViewTexts(repositoryDir, ["src", "nowhere"])).rejects.toThrow("nowhere");
});

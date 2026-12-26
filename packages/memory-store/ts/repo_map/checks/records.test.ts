/**
 * Tests of ./records.ts on a temporary git repository and store: when a page counts as checked, and which scouts are open.
 *
 * - MEMORY_STORE_ROOT points at a temporary directory, since readPageStates takes no store of its own
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { headCommit } from "../git.ts";
import { readNote } from "../notes/read.ts";
import { readDirectories } from "../notes/snapshot.ts";
import { confirmNotes, writeNote } from "../notes/write.ts";
import { writeOverview } from "../pages/page.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import type { OverviewPartsWrite } from "../types.ts";
import { isChecked, readCheckLog, readPageStates, recordStartedCheck, settleCheck } from "./records.ts";
import type { PageKind, SettledCheck, StartedCheck } from "./types.ts";

const WRITER = { role: "coder", id: "writer" };
const CONFIRMER = { role: "scout", id: "confirmer" };
const NOTED_FILE = "src/a.ts";
const FILE_DEEP_BELOW = "src/deep/er/b.ts";
const SCOUT = "scout-1";
const OVERVIEW: OverviewPartsWrite = { summary: "The source.", whereToChange: [{ change: "Change a", paths: [NOTED_FILE] }] };

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
let repositoryDir: string;
let store: ResolvedStore;

beforeEach(async () => {
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, NOTED_FILE, "export const a = 1;\n");
  writeRepositoryFile(repositoryDir, FILE_DEEP_BELOW, "export const b = 1;\n");
  writeRepositoryFile(repositoryDir, "other/c.ts", "export const c = 1;\n");
  commitAll(repositoryDir, "first");
  store = await resolveStore(repositoryDir);
  await writeTestNote("The first text.");
  await writeTestOverview("src", OVERVIEW);
  await writeTestOverview("", { summary: "The repository." });
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

async function writeTestNote(summary: string): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, NOTED_FILE);
  await writeNote({ repositoryDir, path: NOTED_FILE, contentHash: contentHash!, author: WRITER, summary, description: "", consumes: [], provides: [] });
}

/** Write an overview on its latest version; without `parts` confirm it. */
async function writeTestOverview(directory: string, parts?: OverviewPartsWrite): Promise<void> {
  const { directories } = await readDirectories(repositoryDir, { store: store.store, commit: await headCommit(repositoryDir) });
  const overview = directories.find((candidate) => candidate.path === directory)?.overview;
  const result = await writeOverview({ repositoryDir, store: store.store, directory, base: overview?.version ?? null, author: parts ? WRITER : CONFIRMER, parts });
  expect(result.ok).toBe(true);
}

async function pageState(kind: PageKind, path: string) {
  const state = (await readPageStates(repositoryDir, kind)).get(path);
  if (state === undefined) throw new Error(`no stored ${kind} of "${path}"`);
  return state;
}

async function checkPage(kind: PageKind, path: string): Promise<void> {
  const page = await pageState(kind, path);
  await recordStartedCheck(store, { scoutId: SCOUT, pages: [page], exploration: null });
  await settleCheck(store, { scoutId: SCOUT, checked: [page], corrections: [], wrongDocumentation: [] });
}

async function isPageChecked(kind: PageKind, path: string): Promise<boolean> {
  const { settled } = await readCheckLog(store);
  return isChecked(await pageState(kind, path), settled);
}

const changeFile = (path: string): void => writeRepositoryFile(repositoryDir, path, "export const changed = 2;\n");

describe("isChecked", () => {
  const cases: [string, PageKind, string, () => unknown, boolean][] = [
    ["a settled note", "note", NOTED_FILE, () => {}, true],
    ["a note confirmed unchanged", "note", NOTED_FILE, () => confirmNotes({ repositoryDir, paths: [NOTED_FILE], author: CONFIRMER }), true],
    ["a note with another text", "note", NOTED_FILE, () => writeTestNote("Another text."), false],
    ["a note whose file changed", "note", NOTED_FILE, () => changeFile(NOTED_FILE), false],
    ["a settled overview", "overview", "src", () => {}, true],
    ["an overview confirmed unchanged", "overview", "src", () => writeTestOverview("src"), true],
    ["an overview with another text", "overview", "src", () => writeTestOverview("src", { ...OVERVIEW, summary: "Another text." }), false],
    ["an overview with another where-to-change row", "overview", "src", () => writeTestOverview("src", { summary: OVERVIEW.summary }), false],
    ["an overview with a changed file deep below", "overview", "src", () => changeFile(FILE_DEEP_BELOW), false],
    ["an overview with a changed file elsewhere", "overview", "src", () => changeFile("other/c.ts"), true],
    ["the root overview with a changed file deep below", "overview", "", () => changeFile(FILE_DEEP_BELOW), false],
  ];
  test.each(cases)("%s", async (_case, kind, path, change, expected) => {
    await checkPage(kind, path);
    await change();
    expect(await isPageChecked(kind, path)).toBe(expected);
  });
});

describe("the check log", () => {
  test("a started scout is open until it is settled, then answered with all it found", async () => {
    const page = await pageState("note", NOTED_FILE);
    const evidence = [{ path: NOTED_FILE, line: 1 }];
    const finding = { claim: "wrong", correction: "right", errorKind: "outdated" as const, evidence };
    const settled: SettledCheck = {
      scoutId: SCOUT,
      checked: [page],
      corrections: [{ kind: "note", path: NOTED_FILE, ...finding }],
      wrongDocumentation: [{ place: evidence[0]!, ...finding }],
    };
    await recordStartedCheck(store, { scoutId: SCOUT, pages: [page], exploration: null });
    await recordStartedCheck(store, { scoutId: "scout-2", pages: [page], exploration: null });
    await settleCheck(store, settled);

    expect(await readCheckLog(store)).toEqual({ open: [{ scoutId: "scout-2", pages: [page], exploration: null }], settled: [settled] });
  });

  test("a started check keeps the exploration it was started for", async () => {
    const started: StartedCheck = { scoutId: SCOUT, pages: [], exploration: "repository/explorations/first" };
    await recordStartedCheck(store, started);
    expect((await readCheckLog(store)).open).toEqual([started]);
  });

  test("a malformed log fails the read and the append and keeps its bytes", async () => {
    await recordStartedCheck(store, { scoutId: SCOUT, pages: [], exploration: null });
    const logFile = join(store.directory, "checks.jsonl");
    const damagedText = `${readFileSync(logFile, "utf8")}<<<<<<< HEAD\n`;
    writeFileSync(logFile, damagedText);

    const settlement: SettledCheck = { scoutId: SCOUT, checked: [], corrections: [], wrongDocumentation: [] };
    await expect(readCheckLog(store)).rejects.toMatchObject({ code: "store_malformed" });
    await expect(recordStartedCheck(store, { scoutId: "scout-2", pages: [], exploration: null })).rejects.toMatchObject({ code: "store_malformed" });
    await expect(settleCheck(store, settlement)).rejects.toMatchObject({ code: "store_malformed" });
    expect(readFileSync(logFile, "utf8")).toBe(damagedText);
  });
});

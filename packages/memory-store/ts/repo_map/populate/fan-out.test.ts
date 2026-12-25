/**
 * Tests of ./fan-out.ts on a temp git repository with a fake `repomix` on PATH and a fake factory command.
 *
 * - The fake factory plays a notes scout (./test-support.ts) following the test's plan, which writes while it is waited
 *   for; the argv and params of every `scouts.start` are kept
 * - A scout's hour is over by moving this process's clock, never by waiting
 * - repo-map's store root points at a temp directory (MEMORY_STORE_ROOT); no real scout or repomix runs
 */
import { afterEach, beforeEach, describe, expect, setSystemTime, test } from "bun:test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { noteStates, readNote, readRepository, writeNote } from "../index.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { SCOUT_TIME_LIMIT_MS } from "../scouting/scout-rounds.ts";
import type { Group } from "../scouting/types.ts";
import { MAX_CONCURRENT_SCOUTS, populateGroups, populationCandidates } from "./fan-out.ts";
import {
  finishedScoutReply,
  hashedFilesOf,
  isRetry,
  runningScoutReply,
  startFakeFactory,
  writeExecutable,
  writeScoutNotes,
  type FactoryCall,
  type FactoryReply,
  type FakeFactory,
  type ScoutParams,
} from "./test-support.ts";
import type { GroupOutcome } from "./types.ts";

const TEST_TIMEOUT_MS = 60_000;

/** What the fake factory does; a path's behaviour applies to every call whose pack holds it. */
interface FakePlan {
  /** Not written on a first run, written on the retry. */
  omitOnFirstRun?: string[];
  /** Never written. */
  omitAlways?: string[];
  /** On a first run holding the path: this answer, and nothing written; 'stillRunning' at every wait. */
  failOnFirstRun?: Record<string, FailureKind>;
  cost?: number;
  delayMs?: number;
}

type FailureKind = "error" | "stillRunning" | "failed" | "interrupted";

let world: string;
let repositoryDir: string;
let workDirectory: string;
let fakeFactoryPath: string;
let fakeFactory: FakeFactory;
let plan: FakePlan;
/** The `scouts.start` calls. */
let calls: FactoryCall[];
let startedScouts: Map<string, ScoutParams>;
let waitedScoutIds: Set<string>;
let runningScoutIds: Set<string>;
/** The scouts running at once as each scout started, itself included. */
let runningScoutCounts: number[];
const savedEnvironment = { PATH: process.env.PATH, MEMORY_STORE_ROOT: process.env.MEMORY_STORE_ROOT };

beforeEach(() => {
  world = createTemporaryDirectory();
  workDirectory = join(world, "work");
  const binDirectory = join(world, "bin");
  const storeRoot = join(world, "store");
  for (const directory of [workDirectory, binDirectory, storeRoot]) mkdirSync(directory);
  plan = {};
  calls = [];
  startedScouts = new Map();
  waitedScoutIds = new Set();
  runningScoutIds = new Set();
  runningScoutCounts = [];
  writeFakeRepomix(binDirectory);
  fakeFactoryPath = join(binDirectory, "fake-factory");
  fakeFactory = startFakeFactory(fakeFactoryPath, startByPlan, endByPlan);
  process.env.PATH = `${binDirectory}:${savedEnvironment.PATH}`;
  process.env.MEMORY_STORE_ROOT = storeRoot;
});

afterEach(async () => {
  setSystemTime();
  await fakeFactory.stop();
  process.env.PATH = savedEnvironment.PATH;
  if (savedEnvironment.MEMORY_STORE_ROOT === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedEnvironment.MEMORY_STORE_ROOT;
  cleanUpTestWorld();
});

describe("populationCandidates", () => {
  test("unexplored and stale files are candidates, with rewrite also files with a current note, test files never", async () => {
    createRepository({
      "src/unexplored.ts": "export const a = 1;\n",
      "src/unexplored.test.ts": "export const t = 1;\n",
      "src/current.ts": "export const b = 1;\n",
      "src/stale.ts": "export const c = 1;\n",
    });
    await writeTestNote("src/current.ts");
    await writeTestNote("src/stale.ts");
    writeRepositoryFile(repositoryDir, "src/stale.ts", "export const c = 2;\n");
    commitAll(repositoryDir, "change");

    const snapshot = await readRepository(repositoryDir);

    expect(populationCandidates(snapshot.files, false)).toEqual(["src/stale.ts", "src/unexplored.ts"]);
    expect(populationCandidates(snapshot.files, true)).toEqual(["src/current.ts", "src/stale.ts", "src/unexplored.ts"]);
  });

  test("a file with a header comment but no note is a candidate; a file with a current note is not", async () => {
    createRepository({
      "src/headed.ts": "/** Headed module. */\nexport const a = 1;\n",
      "src/noted.ts": "/** Noted module. */\nexport const b = 1;\n",
    });
    await writeTestNote("src/noted.ts");

    const snapshot = await readRepository(repositoryDir);

    expect(snapshot.files.find((file) => file.path === "src/headed.ts")?.status.state).toBe("current");
    expect(populationCandidates(snapshot.files, false)).toEqual(["src/headed.ts"]);
  });
});

describe("populateGroups", () => {
  test("a scout that writes every note gives all files written and one run per group", async () => {
    const groups = createGroups([["src/a.ts", "src/b.ts"], ["lib/c.ts"]]);

    const outcomes = await populate(groups);

    expect(outcomes.map((outcome) => outcome.written)).toEqual([["src/a.ts", "src/b.ts"], ["lib/c.ts"]]);
    expect(outcomes.map((outcome) => outcome.missed)).toEqual([[], []]);
    for (const outcome of outcomes) {
      expect(outcome.scoutRuns).toHaveLength(1);
      expect(outcome.scoutRuns[0]).toEqual({ scoutId: expect.any(String), failure: null, costDollars: null, report: null, mayStillRun: false });
    }
    expect(calls).toHaveLength(2);
    for (const call of calls) {
      expect(call.argv).toEqual(["scouts.start", "-", "--call"]);
      expect(call.params).toMatchObject({ repo: repositoryDir, length: "brief" });
      expect(call.params).not.toHaveProperty("wait");
      expect(call.params).not.toHaveProperty("writes");
    }
  }, TEST_TIMEOUT_MS);

  test("files left out get exactly one retry naming only them; files still missed are in missed", async () => {
    const groups = createGroups([["src/a.ts", "src/b.ts", "src/c.ts"], ["lib/d.ts"]]);
    plan = { omitOnFirstRun: ["src/b.ts"], omitAlways: ["src/c.ts"] };

    const outcomes = await populate(groups);

    expect(outcomes[0].written).toEqual(["src/a.ts", "src/b.ts"]);
    expect(outcomes[0].missed).toEqual(["src/c.ts"]);
    expect(outcomes[0].scoutRuns).toHaveLength(2);
    expect(outcomes[1].scoutRuns).toHaveLength(1);
    const retryConcerns = calls
      .map((call) => call.params.concern)
      .filter((concern) => concern.includes("group-1-retry"));
    expect(retryConcerns).toHaveLength(1);
    expect(retryConcerns[0]).toContain("src/b.ts");
    expect(retryConcerns[0]).toContain("src/c.ts");
    expect(retryConcerns[0]).not.toContain("src/a.ts");
  }, TEST_TIMEOUT_MS);

  const failureKinds: FailureKind[] = ["error", "failed", "interrupted"];
  for (const failureKind of failureKinds) {
    test(`an answer '${failureKind}' gives a failed run and one retry, other groups unaffected`, async () => {
      const groups = createGroups([["src/a.ts"], ["lib/b.ts"]]);
      plan = { failOnFirstRun: { "src/a.ts": failureKind } };

      const outcomes = await populate(groups);

      expect(outcomes[0].scoutRuns).toHaveLength(2);
      expect(outcomes[0].scoutRuns[0].failure).not.toBeNull();
      expect(outcomes[0].scoutRuns[1].failure).toBeNull();
      expect(outcomes[0].written).toEqual(["src/a.ts"]);
      expect(outcomes[1].scoutRuns).toHaveLength(1);
      expect(outcomes[1].written).toEqual(["lib/b.ts"]);
    }, TEST_TIMEOUT_MS);
  }

  test("a scout over the time limit gives a failed run and no retry, other groups unaffected", async () => {
    const groups = createGroups([["src/a.ts"], ["lib/b.ts"]]);
    plan = { failOnFirstRun: { "src/a.ts": "stillRunning" } };

    const populating = populate(groups);
    while (waitedScoutIds.size < groups.length) await Bun.sleep(10);
    setSystemTime(Date.now() + SCOUT_TIME_LIMIT_MS);
    const outcomes = await populating;

    expect(outcomes[0].scoutRuns).toHaveLength(1);
    expect(outcomes[0].scoutRuns[0].failure).not.toBeNull();
    expect(outcomes[0].missed).toEqual(["src/a.ts"]);
    expect(outcomes[1].scoutRuns).toHaveLength(1);
    expect(outcomes[1].written).toEqual(["lib/b.ts"]);
  }, TEST_TIMEOUT_MS);

  test("a factory command that cannot start fails every run and misses every file", async () => {
    const groups = createGroups([["src/a.ts"]]);
    fakeFactoryPath = join(world, "bin", "no-such-factory");

    const [outcome] = await populate(groups);

    expect(outcome.scoutRuns).toHaveLength(2);
    for (const run of outcome.scoutRuns) expect(run.failure).not.toBeNull();
    expect(outcome.missed).toEqual(["src/a.ts"]);
  }, TEST_TIMEOUT_MS);

  test("the concern names the files nothing imports as entry-point candidates, and no other", async () => {
    createRepository({
      "src/main.ts": 'import { value } from "./used.ts";\nexport const main = value;\n',
      "src/used.ts": "export const value = 1;\n",
    });
    const group: Group = { index: 1, parts: ["group-1/"], files: [{ path: "src/main.ts", tokens: 10 }, { path: "src/used.ts", tokens: 10 }], tokens: 20 };

    await populate([group]);

    const [{ concern }] = calls.map((call) => call.params);
    const mentionsOf = (path: string) => concern.split(path).length - 1;
    // each path is listed once; a candidate is named a second time
    expect(mentionsOf("src/main.ts")).toBe(2);
    expect(mentionsOf("src/used.ts")).toBe(1);
  }, TEST_TIMEOUT_MS);

  test(`never runs more than ${MAX_CONCURRENT_SCOUTS} scouts at once`, async () => {
    const groups = createGroups(Array.from({ length: 7 }, (_, fileIndex) => [`src/file-${fileIndex}.ts`]));
    plan = { delayMs: 400 };

    const outcomes = await populate(groups);

    expect(outcomes.every((outcome) => outcome.missed.length === 0)).toBe(true);
    expect(runningScoutCounts).toHaveLength(7);
    expect(Math.max(...runningScoutCounts)).toBeLessThanOrEqual(MAX_CONCURRENT_SCOUTS);
    expect(Math.max(...runningScoutCounts)).toBeGreaterThan(1);
  }, TEST_TIMEOUT_MS);

  test("a note still at its replaced version is missed, retried once, and written once it has another version", async () => {
    const groups = createGroups([["src/a.ts", "src/b.ts"]]);
    const replacedNoteVersions = new Map([
      ["src/a.ts", await writeTestNote("src/a.ts")],
      ["src/b.ts", await writeTestNote("src/b.ts")],
    ]);
    plan = { omitOnFirstRun: ["src/b.ts"] };

    const [outcome] = await populate(groups, replacedNoteVersions);

    expect(outcome.written).toEqual(["src/a.ts", "src/b.ts"]);
    expect(outcome.missed).toEqual([]);
    expect(outcome.scoutRuns).toHaveLength(2);
    const versionsAfter = await noteVersionsOf(["src/a.ts", "src/b.ts"]);
    for (const [path, replacedVersion] of replacedNoteVersions) expect(versionsAfter.get(path)).not.toBe(replacedVersion);
  }, TEST_TIMEOUT_MS);

  test("a note the scout never replaces stays missed; without replaced versions a current note counts as written", async () => {
    const groups = createGroups([["src/a.ts"]]);
    const replacedNoteVersions = new Map([["src/a.ts", await writeTestNote("src/a.ts")]]);
    plan = { omitAlways: ["src/a.ts"] };

    const [rewriteOutcome] = await populate(groups, replacedNoteVersions);
    const [plainOutcome] = await populate(groups);

    expect(rewriteOutcome.missed).toEqual(["src/a.ts"]);
    expect(rewriteOutcome.scoutRuns).toHaveLength(2);
    expect(plainOutcome.written).toEqual(["src/a.ts"]);
    expect(plainOutcome.scoutRuns).toHaveLength(1);
  }, TEST_TIMEOUT_MS);

  test("takes the scout's cost from the answer's usage", async () => {
    const groups = createGroups([["src/a.ts"]]);
    plan = { cost: 0.25 };

    const [outcome] = await populate(groups);

    expect(outcome.scoutRuns[0].costDollars).toBe(0.25);
  }, TEST_TIMEOUT_MS);
});

function populate(groups: Group[], replacedNoteVersions = new Map<string, string>()): Promise<GroupOutcome[]> {
  return populateGroups({ repositoryDir, groups, workDirectory, factoryCommand: fakeFactoryPath, replacedNoteVersions });
}

/** Writes a current note for `path` as an earlier run would have; answers its version. */
async function writeTestNote(path: string): Promise<string> {
  const { contentHash } = await readNote(repositoryDir, path);
  if (contentHash === null) throw new Error(`no content hash for ${path}`);
  const note = { summary: `Earlier note of ${path}`, description: "", consumes: [], provides: [] };
  const entry = await writeNote({ repositoryDir, path, contentHash, author: { role: "coder", id: "test" }, ...note });
  if (entry.note === null) throw new Error(`no note stored for ${path}`);
  return entry.note.version;
}

async function noteVersionsOf(paths: string[]): Promise<Map<string, string | undefined>> {
  const entries = await noteStates(repositoryDir, paths);
  return new Map(entries.map((entry) => [entry.path, entry.note?.version]));
}

/** Commits one small file per path into the repository and answers one group per path list. */
function createGroups(groupPaths: string[][]): Group[] {
  const files = Object.fromEntries(groupPaths.flat().map((path) => [path, `export const value = "${path}";\n`]));
  createRepository(files);
  return groupPaths.map((paths, groupIndex) => ({
    index: groupIndex + 1,
    parts: [`group-${groupIndex + 1}/`],
    files: paths.map((path) => ({ path, tokens: 10 })),
    tokens: 10 * paths.length,
  }));
}

async function startByPlan(call: FactoryCall): Promise<FactoryReply> {
  calls.push(call);
  if (plannedFailureOf(call.params) === "error") {
    return { answer: { error: { code: "internal", message: "fake failure", detail: null } }, exitCode: 1 };
  }

  const scoutId = crypto.randomUUID();
  startedScouts.set(scoutId, call.params);
  runningScoutIds.add(scoutId);
  runningScoutCounts.push(runningScoutIds.size);
  return runningScoutReply(scoutId);
}

async function endByPlan(scoutId: string): Promise<FactoryReply> {
  const params = startedScouts.get(scoutId)!;
  waitedScoutIds.add(scoutId);
  await Bun.sleep(plan.delayMs ?? 0);
  const failureKind = plannedFailureOf(params);
  if (failureKind === "stillRunning") return runningScoutReply(scoutId);

  runningScoutIds.delete(scoutId);
  if (failureKind === "failed") return finishedScoutReply({ id: scoutId, state: "failed", error: "fake failure" });
  if (failureKind === "interrupted") return finishedScoutReply({ id: scoutId, interrupted: true });

  const omittedOnThisRun = isRetry(params) ? [] : (plan.omitOnFirstRun ?? []);
  await writeScoutNotes(params, new Set([...(plan.omitAlways ?? []), ...omittedOnThisRun]));
  return finishedScoutReply({ id: scoutId, usage: plan.cost === undefined ? null : { cost: plan.cost } });
}

function plannedFailureOf(params: ScoutParams): FailureKind | undefined {
  if (isRetry(params)) return undefined;
  const failureKinds = hashedFilesOf(params).map(([path]) => plan.failOnFirstRun?.[path]);
  return failureKinds.find((kind) => kind !== undefined);
}

function writeFakeRepomix(binDirectory: string): void {
  const script = `#!/usr/bin/env bash
set -euo pipefail
output=""
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--output" ]]; then output="$2"; shift; fi
  shift
done
: > "$output"
while IFS= read -r path; do
  [[ -z "$path" ]] && continue
  { printf '<file path="%s">\\n' "$path"; cat "$path"; printf '</file>\\n'; } >> "$output"
done
`;
  writeExecutable(join(binDirectory, "repomix"), script);
}

function createRepository(files: Record<string, string>): void {
  repositoryDir = createCommittedRepository(files).repositoryDir;
}

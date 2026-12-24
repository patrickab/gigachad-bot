/**
 * Tests of ./fan-out.ts on a temp git repository with a fake `repomix` on PATH and a fake factory command.
 *
 * - The fake factory plays a scout: `scouts.start` logs its argv and params, `scouts.get` reads the pack's content hash
 *   header and writes notes through repo-map's writeNote, following a plan file of the test
 * - A scout's hour is over by moving this process's clock, never by waiting
 * - repo-map's store root points at a temp directory (MEMORY_STORE_ROOT); no real scout or repomix runs
 */
import { afterEach, beforeEach, describe, expect, setSystemTime, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { noteStates, readNote, writeNote } from "../index.ts";
import { MAX_CONCURRENT_SCOUTS, populateGroups } from "./fan-out.ts";
import { SCOUT_TIME_LIMIT_MS } from "./scout-rounds.ts";
import type { Group, GroupOutcome } from "./types.ts";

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

interface LoggedCall {
  argv: string[];
  params: { concern: string; repo: string; length: string };
}

let world: string;
let repositoryDir: string;
let workDirectory: string;
let callLogDirectory: string;
let waitedScoutsDirectory: string;
let concurrencyLogPath: string;
let planPath: string;
let fakeFactoryPath: string;
const savedEnvironment = { PATH: process.env.PATH, MEMORY_STORE_ROOT: process.env.MEMORY_STORE_ROOT };

beforeEach(() => {
  world = mkdtempSync(join(tmpdir(), "fan-out-test-"));
  repositoryDir = join(world, "repository");
  workDirectory = join(world, "work");
  callLogDirectory = join(world, "calls");
  waitedScoutsDirectory = join(world, "waited");
  concurrencyLogPath = join(world, "concurrency.log");
  planPath = join(world, "plan.json");
  const binDirectory = join(world, "bin");
  const storeRoot = join(world, "store");
  for (const directory of [repositoryDir, workDirectory, callLogDirectory, waitedScoutsDirectory, binDirectory, storeRoot, join(world, "running")]) {
    mkdirSync(directory);
  }
  writeFakeRepomix(binDirectory);
  fakeFactoryPath = writeFakeFactory(binDirectory);
  process.env.PATH = `${binDirectory}:${savedEnvironment.PATH}`;
  process.env.MEMORY_STORE_ROOT = storeRoot;
});

afterEach(() => {
  setSystemTime();
  process.env.PATH = savedEnvironment.PATH;
  if (savedEnvironment.MEMORY_STORE_ROOT === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedEnvironment.MEMORY_STORE_ROOT;
  rmSync(world, { recursive: true, force: true });
});

describe("populateGroups", () => {
  test("a scout that writes every note gives all files written and one run per group", async () => {
    const groups = createGroups([["src/a.ts", "src/b.ts"], ["lib/c.ts"]]);
    writePlan({});

    const outcomes = await populate(groups);

    expect(outcomes.map((outcome) => outcome.written)).toEqual([["src/a.ts", "src/b.ts"], ["lib/c.ts"]]);
    expect(outcomes.map((outcome) => outcome.missed)).toEqual([[], []]);
    for (const outcome of outcomes) {
      expect(outcome.scoutRuns).toHaveLength(1);
      expect(outcome.scoutRuns[0]).toEqual({ scoutId: expect.any(String), failure: null, costDollars: null, report: null, mayStillRun: false });
    }
    const calls = loggedCalls();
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
    writePlan({ omitOnFirstRun: ["src/b.ts"], omitAlways: ["src/c.ts"] });

    const outcomes = await populate(groups);

    expect(outcomes[0].written).toEqual(["src/a.ts", "src/b.ts"]);
    expect(outcomes[0].missed).toEqual(["src/c.ts"]);
    expect(outcomes[0].scoutRuns).toHaveLength(2);
    expect(outcomes[1].scoutRuns).toHaveLength(1);
    const retryConcerns = loggedCalls()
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
      writePlan({ failOnFirstRun: { "src/a.ts": failureKind } });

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
    writePlan({ failOnFirstRun: { "src/a.ts": "stillRunning" } });

    const populating = populate(groups);
    while (readdirSync(waitedScoutsDirectory).length < groups.length) await Bun.sleep(10);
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
    createGitRepository(repositoryDir, {
      "src/main.ts": 'import { value } from "./used.ts";\nexport const main = value;\n',
      "src/used.ts": "export const value = 1;\n",
    });
    const group: Group = { index: 1, parts: ["group-1/"], files: [{ path: "src/main.ts", tokens: 10 }, { path: "src/used.ts", tokens: 10 }], tokens: 20 };
    writePlan({});

    await populate([group]);

    const [{ concern }] = loggedCalls().map((call) => call.params);
    const mentionsOf = (path: string) => concern.split(path).length - 1;
    // each path is listed once; a candidate is named a second time
    expect(mentionsOf("src/main.ts")).toBe(2);
    expect(mentionsOf("src/used.ts")).toBe(1);
  }, TEST_TIMEOUT_MS);

  test(`never runs more than ${MAX_CONCURRENT_SCOUTS} scouts at once`, async () => {
    const groups = createGroups(Array.from({ length: 7 }, (_, fileIndex) => [`src/file-${fileIndex}.ts`]));
    writePlan({ delayMs: 400 });

    const outcomes = await populate(groups);

    expect(outcomes.every((outcome) => outcome.missed.length === 0)).toBe(true);
    const runningScoutCounts = readFileSync(concurrencyLogPath, "utf8").trim().split("\n").map(Number);
    expect(runningScoutCounts).toHaveLength(7);
    expect(Math.max(...runningScoutCounts)).toBeLessThanOrEqual(MAX_CONCURRENT_SCOUTS);
    expect(Math.max(...runningScoutCounts)).toBeGreaterThan(1);
  }, TEST_TIMEOUT_MS);

  test("packs with the repomix first on the PATH of the moment", async () => {
    const groups = createGroups([["src/a.ts"]]);
    writePlan({});

    await populate(groups);

    expect(existsSync(fakeRepomixRunMarker())).toBe(true);
  }, TEST_TIMEOUT_MS);

  test("a note still at its replaced version is missed, retried once, and written once it has another version", async () => {
    const groups = createGroups([["src/a.ts", "src/b.ts"]]);
    const replacedNoteVersions = new Map([
      ["src/a.ts", await writeTestNote("src/a.ts")],
      ["src/b.ts", await writeTestNote("src/b.ts")],
    ]);
    writePlan({ omitOnFirstRun: ["src/b.ts"] });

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
    writePlan({ omitAlways: ["src/a.ts"] });

    const [rewriteOutcome] = await populate(groups, replacedNoteVersions);
    const [plainOutcome] = await populate(groups);

    expect(rewriteOutcome.missed).toEqual(["src/a.ts"]);
    expect(rewriteOutcome.scoutRuns).toHaveLength(2);
    expect(plainOutcome.written).toEqual(["src/a.ts"]);
    expect(plainOutcome.scoutRuns).toHaveLength(1);
  }, TEST_TIMEOUT_MS);

  test("takes the scout's cost from the answer's usage", async () => {
    const groups = createGroups([["src/a.ts"]]);
    writePlan({ cost: 0.25 });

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
  createGitRepository(repositoryDir, files);
  return groupPaths.map((paths, groupIndex) => ({
    index: groupIndex + 1,
    parts: [`group-${groupIndex + 1}/`],
    files: paths.map((path) => ({ path, tokens: 10 })),
    tokens: 10 * paths.length,
  }));
}

function writePlan(plan: FakePlan): void {
  writeFileSync(planPath, JSON.stringify(plan));
}

/** The `scouts.start` calls. */
function loggedCalls(): LoggedCall[] {
  return readdirSync(callLogDirectory).map((name) => JSON.parse(readFileSync(join(callLogDirectory, name), "utf8")) as LoggedCall);
}

/** A bun script playing the factory's `scouts.start` and `scouts.get`, a scout working within its `scouts.get`; paths of the test world are baked in. */
function writeFakeFactory(binDirectory: string): string {
  const repoMapEntry = join(import.meta.dir, "../index.ts");
  const script = `#!${process.execPath}
import { appendFileSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { writeNote } from ${JSON.stringify(repoMapEntry)};

const isStart = process.argv[2] === "scouts.start";
const callParams = JSON.parse(await Bun.stdin.text());
const scoutId = isStart ? crypto.randomUUID() : callParams.id;
const callLogPath = join(${JSON.stringify(callLogDirectory)}, scoutId + ".json");
if (isStart) writeFileSync(callLogPath, JSON.stringify({ argv: process.argv.slice(2), params: callParams }));
const { params } = JSON.parse(readFileSync(callLogPath, "utf8"));
const plan = JSON.parse(readFileSync(${JSON.stringify(planPath)}, "utf8"));
const runningDirectory = ${JSON.stringify(join(world, "running"))};

const firstPartPath = params.concern.match(/^- (\\S*part-001\\.txt)$/m)[1];
const isRetry = firstPartPath.includes("-retry/");
const headerLines = readFileSync(firstPartPath, "utf8").split("\\n").slice(1);
const hashedFiles = headerLines.slice(0, headerLines.findIndex((line) => !line.includes("\\t"))).map((line) => line.split("\\t"));

const scout = { id: scoutId, state: "done", error: null, interrupted: false, usage: plan.cost === undefined ? null : { cost: plan.cost }, report: null };
const failureKind = isRetry ? undefined : hashedFiles.map(([path]) => plan.failOnFirstRun?.[path]).find(Boolean);
if (failureKind === "error") {
  console.log(JSON.stringify({ error: { code: "internal", message: "fake failure", detail: null } }));
  process.exit(1);
}
if (isStart) {
  writeFileSync(join(runningDirectory, scoutId), "");
  appendFileSync(${JSON.stringify(concurrencyLogPath)}, readdirSync(runningDirectory).length + "\\n");
  console.log(JSON.stringify({ result: { scout: { ...scout, state: "running" }, timedOut: false, joined: false } }));
  process.exit(0);
}

writeFileSync(join(${JSON.stringify(waitedScoutsDirectory)}, scoutId), "");
await Bun.sleep(plan.delayMs ?? 0);
if (failureKind === "stillRunning") {
  console.log(JSON.stringify({ result: { scout: { ...scout, state: "running" } } }));
  process.exit(0);
}
rmSync(join(runningDirectory, scoutId));
if (failureKind !== undefined) {
  if (failureKind === "failed") Object.assign(scout, { state: "failed", error: "fake failure" });
  if (failureKind === "interrupted") scout.interrupted = true;
  console.log(JSON.stringify({ result: { scout } }));
  process.exit(0);
}

const omitted = new Set([...(plan.omitAlways ?? []), ...(isRetry ? [] : plan.omitOnFirstRun ?? [])]);
for (const [path, contentHash] of hashedFiles) {
  if (omitted.has(path)) continue;
  await writeNote({
    repositoryDir: params.repo, path, contentHash, author: { role: "scout", id: "fake" },
    summary: "Fake note of " + path, description: "", consumes: [], provides: [],
  });
}
console.log(JSON.stringify({ result: { scout } }));
`;
  const scriptPath = join(binDirectory, "fake-factory");
  writeFileSync(scriptPath, script);
  chmodSync(scriptPath, 0o755);
  return scriptPath;
}

function fakeRepomixRunMarker(): string {
  return join(world, "repomix-ran");
}

function writeFakeRepomix(binDirectory: string): void {
  const script = `#!/usr/bin/env bash
set -euo pipefail
touch ${JSON.stringify(fakeRepomixRunMarker())}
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
  const scriptPath = join(binDirectory, "repomix");
  writeFileSync(scriptPath, script);
  chmodSync(scriptPath, 0o755);
}

function createGitRepository(directory: string, files: Record<string, string>): void {
  for (const [path, content] of Object.entries(files)) {
    mkdirSync(join(directory, path, ".."), { recursive: true });
    writeFileSync(join(directory, path), content);
  }
  git(directory, "init", "--quiet");
  git(directory, "add", ".");
  git(directory, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--quiet", "-m", "init");
}

function git(directory: string, ...args: string[]): void {
  const result = Bun.spawnSync(["git", ...args], { cwd: directory });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
}

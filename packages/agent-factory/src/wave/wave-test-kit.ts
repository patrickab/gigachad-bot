/**
 * What the wave runner's tests share: real git repos in a temp dir, the wave's tasks as records with sessions of
 * their own.
 *
 * - `const test = useWaveFixture()`, once at the top of a test file: its own scratch dir, a fresh case dir (`caseDir`)
 *   and environment per test, every wave runner stopped after each, the scratch dir removed after the file
 * - Session files written by hand (`writeJsonl`, `sessionCall`, `endedScout`) hold Pi's on-disk entry shapes, so a
 *   test can sum their usage on its own
 * - `liveWaveRunner` stands in for a wave's live runner; `lookTwice` waits for two looks of the runner of `WAVE()`
 * - `writeOrchestratorSession` and `writeStartedTask` write an orchestrator's or a started task's session with what
 *   readers find it by
 * - `addGoal` and `goalWave` write a goal and a wave serving it by hand, for waves linked across plans; they need a home
 *   and no fixture of this file
 * - `forgetLanding` leaves a landed wave as a runner does that died right after the target moved
 * - `beforePlanRecordsLock` puts a change of the brainstorm between a caller's first look and the lock it decides under
 */
import { randomBytes } from "node:crypto";
import { afterAll, afterEach, expect, spyOn } from "bun:test";
import { Log } from "memory-store";
import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { callAction } from "../core.ts";
import { stopRunners } from "../task/launch.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { caseDigits, caseSerial, caseTests, copyRepoTemplate, factoryGit, git, GIT_ENV, removeHome, restoreEnv, until } from "../base/base-test-kit.ts";
import { runnerHolding, TASK_ENTRY, writeSession } from "../task/core-test-kit.ts";
import { listTasks, taskLockPath, writeTask, type TaskRecord } from "../task/tasks.ts";
import type { WaveEvent, WaveFold } from "./wave-record.ts";
import { lockWave, stopWaveRunners, waveLockPath, appendWaveEvent, appendWaveEvents, createWave, listWaves, liveWaveRunners, pokeWave, readWave, wavePath, wavePokePath } from "./wave-store.ts";
import { unlockFile } from "../base/lock.ts";
import { factoryHome } from "../base/home.ts";
import { NO_USAGE } from "../base/util.ts";
import type { State, Usage, WaveDeclaration, WaveView } from "../answers.ts";
import { recordAgentLaunch, type AgentCaller } from "../agents/agent-runs.ts";
import type { AgentRole } from "../agents/agent-roles.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { orchestratorHome } from "./orchestrator.ts";
import { waveCommitsRef } from "./wave-review.ts";
import * as brainstormModule from "../plan/brainstorm.ts";
import { recordScoutState, scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";

export let caseDir: string;
type Overrides = Parameters<typeof createWave>[0]["overrides"];

/** Sets up the test file's fixture and registers its hooks; answers the file's `test`. */
export function useWaveFixture(): ReturnType<typeof caseTests> {
  const savedEnv = { ...process.env };
  const scratch = realpathSync(mkdtempSync(join(tmpdir(), "wave-")));
  afterEach(async () => {
    // Every runner a test started, before the home goes: wave runners first, they would start tasks.
    for (const wave of await listWaves({ scope: "all" })) await stopWaveRunners(wave.declaration.id);
    for (const record of await listTasks()) await stopRunners(record);
    restoreEnv(savedEnv);
  });
  afterAll(() => removeHome(scratch));
  return caseTests(() => {
    caseDir = join(scratch, `case-${caseSerial()}`);
    mkdirSync(caseDir);
    Object.assign(process.env, { HOME: scratch, PI_CODING_AGENT_DIR: join(caseDir, "agent"), FACTORY_FAKE_PI_LOG: join(caseDir, "fake-pi.log"), ...GIT_ENV });
  });
}

export function commit(cwd: string, file: string, text: string, message: string): string {
  writeFileSync(join(cwd, file), text);
  git(cwd, "add", "-A");
  git(cwd, "commit", "--quiet", "-m", message);
  return git(cwd, "rev-parse", "HEAD");
}

/** Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. */
export const RUN = randomBytes(2).toString("hex");
export const WAVE = (): string => `30000000-${RUN}-4000-8000-${caseDigits()}`;
export const TAG = "factory/w1";
export const BRANCH = "main-factory-w1";
export const taskId = (n: number): string => `40000000-${RUN}-4000-8000-${caseDigits(caseSerial() * 10 + n)}`;

/** The record of the wave's task `key`, the `n`th: its branch `task-<key>` (not made). */
export function taskRecord(repo: string, key: string, n: number): TaskRecord {
  const branch = `task-${key}`;
  return { id: taskId(n), repo, branch, title: `feat: Task ${key}`, sessionId: `session-${RUN}-${caseSerial()}-${key}`, sessionDir: join(caseDir, "sessions"), createdAt: `2026-01-01T00:00:0${n}.000Z`, tag: TAG, plan: null, wave: WAVE(), origin: null };
}

/** The commits of a branch: `[file, text, message]` each. */
type BranchCommits = [file: string, text: string, message: string][];
type WaveBranches = { wave: BranchCommits; tasks: Record<string, BranchCommits> };

/** The case's repo, `main` checked out with `factory.yaml` (`config` without the rendered map); on it the wave's central branch with its commits, on that the tasks' branches with theirs. */
function makeWaveRepo(config: string, branches: WaveBranches): string {
  const repo = join(caseDir, "repo");
  copyRepoTemplate(repo, JSON.stringify([config, branches]), (template) => {
    const makeBranch = (branch: string, start: string, commits: BranchCommits) => {
      git(template, "checkout", "--quiet", "-b", branch, start);
      for (const [file, text, message] of commits) commit(template, file, text, message);
    };
    writeFileSync(join(template, "factory.yaml"), `${config}render_map: false\n`);
    commit(template, "a.txt", "a\n", "init");
    makeBranch(BRANCH, "main", branches.wave);
    for (const [key, commits] of Object.entries(branches.tasks)) makeBranch(`task-${key}`, BRANCH, commits);
    git(template, "checkout", "--quiet", "main");
  });
  return repo;
}

/** Every task of the wave has a review of its own. The repo of `makeWaveRepo` and the wave on it, declared with `specs`, the `n`th with id `taskId(n)`. */
async function declareWave(config: string, specs: { key: string; after: string[] }[], overrides: Overrides, branches: WaveBranches, plan: string | null = null, goal?: string): Promise<string> {
  const repo = makeWaveRepo(config, branches);
  const base = readFileSync(join(repo, ".git", "refs", "heads", "main"), "utf8").trim();
  await createWave({ id: WAVE(), repo, tag: TAG, plan, title: "feat: Wave one", request: "Check b and c.\nKeep it small.", branch: BRANCH, target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides, ...(goal === undefined ? {} : { goal }) });
  await appendWaveEvent(WAVE(), { kind: "tasks", tasks: specs.map(({ key, after }, index) => ({ key, title: `feat: Task ${key}`, request: `do ${key}`, after, review: true, id: taskId(index + 1) })) });
  // An orchestrated wave's orchestrator declared these tasks: it builds.
  if (goal !== undefined) await appendWaveEvent(WAVE(), { kind: "stage", stage: "building", reason: null });
  return repo;
}

/** Writes the task's record, its session resting in `state`, and the wave's `task` event of it. */
async function addTask(record: TaskRecord, key: string, state: string): Promise<void> {
  await writeTask(record);
  setState(key, state);
  await appendWaveEvent(WAVE(), { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
}

/**
 * A wave whose tasks' runs are over: the wave's central branch holds one commit per task (a adds b.txt, then b after a adds
 * c.txt), the tasks' sessions rest in `state`; with `goal` it is orchestrated. Returns the repo.
 */
export async function waveRepo(config = 'gates:\n  - ["true"]\n', state = "done", overrides: Overrides = {}, plan: string | null = null, goal?: string): Promise<string> {
  const specs = [
    { key: "a", after: [] },
    { key: "b", after: ["a"] },
  ];
  const wave: BranchCommits = [
    ["b.txt", "b\n", "feat: add b"],
    ["c.txt", "c\n", "feat: add c"],
  ];
  const repo = await declareWave(config, specs, overrides, { wave, tasks: {} }, plan, goal);
  for (const [index, { key }] of specs.entries()) await addTask(taskRecord(repo, key, index + 1), key, state);
  return repo;
}

/**
 * Asserts the wave `WAVE()`, of no plan, landed on `main` as one commit on `below` (main's log under it, newest
 * first): the wave's title, the tree of its ref, whose commit only the factory's git shows as merged, `subjects` (oldest first) its task commits under the ref.
 */
export function expectLandedAsOne(repo: string, below: string, subjects = ["feat: add b", "feat: add c"]): void {
  const ref = waveCommitsRef({ id: WAVE(), tag: TAG });
  expect(git(repo, "log", "--format=%s", "main")).toBe(`feat: Wave one\n${below}`);
  expect(factoryGit(repo, "rev-parse", "main^2")).toBe(git(repo, "rev-parse", ref));
  expect(git(repo, "rev-parse", "main^{tree}")).toBe(git(repo, "rev-parse", `${ref}^{tree}`));
  expect(git(repo, "log", "--reverse", "--no-merges", "--format=%s", `main^..${ref}`)).toBe(subjects.join("\n"));
}

/** Cuts the log of the wave `WAVE()` back to before its `merge` event and drops the record of landed commits: as if its runner died after the target moved. */
export function forgetLanding(): void {
  const lines = readFileSync(wavePath(WAVE()), "utf8").split("\n").filter(Boolean);
  const mergeIndex = lines.findIndex((line) => (JSON.parse(line) as { data?: { kind?: string } }).data?.kind === "merge");
  expect(mergeIndex).toBeGreaterThan(0);
  writeFileSync(wavePath(WAVE()), `${lines.slice(0, mergeIndex).join("\n")}\n`);
  rmSync(join(factoryHome(), "landed-commits.jsonl"), { force: true });
}

/** A folder with the task's branch checked out, for a test that works on the branch by hand; remove it after. */
export function branchFolder(record: TaskRecord): string {
  const work = join(caseDir, record.branch);
  git(record.repo, "worktree", "add", "--quiet", work, record.branch);
  return work;
}

/** A wave whose tasks `keys` each rest in `state` on a task branch off the wave's central branch with `<key>.txt` committed, as commit-on-rest leaves it. */
export async function eachWave(keys: string[], state = "reviewing", plan: string | null = null, goal?: string): Promise<string> {
  const tasks = Object.fromEntries(keys.map((key): [string, BranchCommits] => [key, [[`${key}.txt`, `${key} one\n`, "chore: the task's work at rest"]]]));
  const repo = await declareWave('gates:\n  - ["true"]\n', keys.map((key) => ({ key, after: [] })), {}, { wave: [], tasks }, plan, goal);
  for (const [index, key] of keys.entries()) await addTask(taskRecord(repo, key, index + 1), key, state);
  return repo;
}

/** A commit on the wave's central branch, checked out nowhere: `fast-import` makes it in one process, without a worktree. */
export function waveCommit(repo: string, file: string, text: string, message: string): void {
  commitOnBranch(repo, BRANCH, file, text, message);
}

function commitOnBranch(repo: string, name: string, file: string, text: string, message: string): void {
  const data = (content: string) => `data ${Buffer.byteLength(content)}\n${content}\n`;
  const author = `${GIT_ENV.GIT_COMMITTER_NAME} <${GIT_ENV.GIT_COMMITTER_EMAIL}> now`;
  const branch = `refs/heads/${name}`;
  const stream = `commit ${branch}\ncommitter ${author}\n${data(`${message}\n`)}from ${branch}^0\nM 100644 inline ${file}\n${data(text)}`;
  execFileSync("git", ["fast-import", "--quiet", "--date-format=now"], { cwd: repo, input: stream, stdio: ["pipe", "ignore", "pipe"] });
}

export const REVIEWER = { tier: "big" as const, model: "test/reviewer", thinking: null };

/** Records an approving final review of the wave's central branch as it is: a test of what comes after it needs no reviewer. */
export async function approveBranch(repo: string): Promise<void> {
  await appendWaveEvent(WAVE(), { kind: "review", round: 1, commit: git(repo, "rev-parse", BRANCH), sessionId: null, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: NO_USAGE, wallMs: 0 });
}

/** The session file of the wave's task `key`. */
export const sessionPath = (key: string): string => join(caseDir, "sessions", `2026-01-01T00-00-00-000Z_session-${RUN}-${caseSerial()}-${key}.jsonl`);

/** Appends a state to the session of the wave's task `key` (made with its header and task entry when missing). */
export function setState(key: string, state: string, round = 1): void {
  mkdirSync(join(caseDir, "sessions"), { recursive: true });
  if (!existsSync(sessionPath(key))) {
    // As an earlier run in a folder since gone left it: a runner moves the session to its pi-slot.
    const header = { type: "session", version: 3, id: `session-${RUN}-${caseSerial()}-${key}`, cwd: join(caseDir, "gone") };
    const taskEntry = { ...TASK_ENTRY, data: { ...TASK_ENTRY.data, branch: `task-${key}` } };
    writeFileSync(sessionPath(key), `${JSON.stringify(header)}\n${JSON.stringify(taskEntry)}\n`);
  }
  appendFileSync(sessionPath(key), `${JSON.stringify({ type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:00.000Z", data: { state, round, reason: "r" } })}\n`);
}

/** Until the test's end a runner lives for each started task: without one a task at work reads interrupted, and the wave stands still. */
export async function keepTaskRunners(): Promise<void> {
  const { fold } = await readWave(WAVE());
  for (const { id, sessionId } of fold.tasks.filter((task) => task.started)) {
    await runnerHolding(taskLockPath(id), sessionId as string, { ...process.env, FACTORY_FAKE_RUNNER_END: join(caseDir, `runner-end-${id}`) });
  }
}

export const getWave = async (): Promise<WaveView> => ((await callAction("waves.get", { id: WAVE() })) as { wave: WaveView }).wave;
type Event = { at?: string; kind: string; stage?: string; reason?: string | null; detail?: string; dropped?: string[]; key?: string; taskId?: string; standstill?: string };
export const timeline = async (): Promise<Event[]> => (await readWave(WAVE())).events as Event[];
/** The dirs of the pi-slots a live process holds for the wave. */
export const waveHeldSlots = async (): Promise<string[]> =>
  (await lookPiSlots()).slots.filter(({ owner }) => owner?.kind === "wave" && owner.id === WAVE()).map(({ slot }) => slot.dir);

/** Holds the runner's lock in this process while `act` runs: a poke leaves its marker and starts no runner. */
export async function holding<T>(act: () => Promise<T>): Promise<T> {
  await lockWave(WAVE());
  try {
    return await act();
  } finally {
    await unlockFile(waveLockPath(WAVE()));
  }
}

/** A goal of the plan `planName` in the brainstorm of `brainstormRepo` that links to the goals `after`; `repo` builds it, by default that repository. */
export async function addGoal(brainstormRepo: string, planName: string, after: string[] = [], repo = ""): Promise<string> {
  const { logs } = await brainstormModule.openBrainstorm(brainstormRepo);
  return (await logs.specification.add({ plan_name: planName, title: "feat: a goal", after, repo }, "user")).id;
}

/** Writes the plan name or the links of the goal `goalId`, as the user does. */
export async function editGoal(brainstormRepo: string, goalId: string, changes: { plan_name?: string; after?: string[] }): Promise<void> {
  const { specification } = (await brainstormModule.openBrainstorm(brainstormRepo)).logs;
  await specification.edit(goalId, changes, "user", (await specification.get(goalId))!.seq, "the test changes the goal");
}

/** Runs `change` each time a caller asks for the plan-records lock, before it gets it, until `restore`. */
export function beforePlanRecordsLock(change: () => Promise<void>): { restore: () => void } {
  const takeLock = brainstormModule.withPlanRecordsLock;
  const asked = spyOn(brainstormModule, "withPlanRecordsLock").mockImplementation(async (repo, run, signal) => {
    await change();
    return takeLock(repo, run, signal);
  });
  return { restore: () => asked.mockRestore() };
}

/** A wave `<planName>/<name>` of the plan store `<repo>/<planName>`, serving `goals`; its branch off `target` holds one commit, of `<planName>-<name>.txt`. */
export async function goalWave(repo: string, planName: string, name: string, goals: string[], { target = planName, isQueued }: { target?: string; isQueued?: true } = {}): Promise<string> {
  const id = crypto.randomUUID();
  const branch = `${target}-${name}`;
  const base = git(repo, "rev-parse", target);
  git(repo, "branch", branch, target);
  if (isQueued === undefined) commitOnBranch(repo, branch, `${planName}-${name}.txt`, "work\n", `feat: ${name}`);
  await createWave(declaration(id, { repo, plan: `${basename(repo)}/${planName}`, tag: `${planName}/${name}`, branch, target, base, specifications: goals, createdAt: new Date().toISOString(), ...(isQueued ? { isQueued } : {}) }));
  return id;
}

/** Gives the building wave a started task `a` whose record is gone and a task `b` after it: `b` can never start, the wave stands still. */
export async function standStill(id: string): Promise<void> {
  const [first, second] = [crypto.randomUUID(), crypto.randomUUID()];
  await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "a", title: "feat: a", request: "r", after: [], id: first }, { key: "b", title: "feat: b", request: "r", after: ["a"], id: second }] });
  await appendWaveEvent(id, { kind: "task", key: "a", taskId: first, sessionId: "session-a" });
}

/** The wave is built and rests without a runner, as a rejected one does. */
export async function setBuilt(id: string): Promise<void> {
  await appendWaveEvent(id, { kind: "stage", stage: "blocked", reason: "rejected", built: true });
}

export function uuid(n: number): string {
  return `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
}

/** Appends an event of a newer release to the wave's log, which this one cannot read. */
export function makeUnreadable(waveId: string): void {
  const lastAction = JSON.parse(readFileSync(wavePath(waveId), "utf8").trimEnd().split("\n").at(-1)!);
  appendFileSync(wavePath(waveId), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: "from_a_newer_release" } })}\n`);
}

export function declaration(id: string, overrides: Partial<WaveDeclaration> = {}): WaveDeclaration {
  return {
    id,
    repo: "/repo/a",
    tag: "factory/w1",
    plan: "plan/w1.md",
    title: "Wave one",
    request: "Review the wave",
    branch: "main-factory-w1",
    target: "main",
    base: "abc123",
    origin: "session-0",
    createdAt: "2026-01-01T00:00:00.000Z",
    overrides: {},
    ...overrides,
  };
}

export const spec = (key: string, after: string[] = []) => ({ key, title: `Task ${key}`, request: `do ${key}`, after, id: `id-${key}` });
export const states = (entries: Record<string, State | null>) => new Map(Object.entries(entries));

export let waves = 100;
/** The fold `readWave` answers for a new wave with `events` (its own home: the id's first 8 characters name it). */
export async function read(events: WaveEvent[], overrides: Partial<WaveDeclaration> = {}): Promise<WaveFold> {
  const id = `${String(waves++).padStart(8, "0")}-0000-4000-8000-000000000000`;
  await createWave(declaration(id, overrides));
  await appendWaveEvents(id, events);
  return (await readWave(id)).fold;
}

export function folded(tasks: ReturnType<typeof spec>[], started: string[] = []): Promise<WaveFold> {
  const events: WaveEvent[] = [{ at: "t1", kind: "tasks", tasks }];
  for (const key of started) events.push({ at: "t2", kind: "task", key, taskId: `id-${key}`, sessionId: `s-${key}` });
  return read(events);
}

export const stage = (to: "building" | "orchestrating"): WaveEvent => ({ at: "t2", kind: "stage", stage: to, reason: null });

/** Records a launch of the agent `handle` in `session` as its launch does, for a session a test writes by hand: readers find sessions only through records. */
export async function seedAgentRecord(handle: string, role: AgentRole, caller: AgentCaller, session: AgentSession): Promise<void> {
  await recordAgentLaunch({ handle, role, caller, session, at: new Date().toISOString() });
}

/** `seedAgentRecord` of the orchestrator of the wave `id`, its session in its home. */
export async function seedOrchestratorRecord(id: string): Promise<void> {
  const { dir, sessionId } = orchestratorHome(id);
  await seedAgentRecord(`orchestrator:${id}`, "orchestrator", { kind: "wave", id }, { dir, id: sessionId });
}

/** Writes `entries` as the session of the orchestrator of the wave `id` and records its launch; answers the session file. */
export async function writeOrchestratorSession(id: string, entries: readonly object[]): Promise<string> {
  const { dir, sessionId } = orchestratorHome(id);
  const path = writeJsonl(join(dir, `0_${sessionId}.jsonl`), entries);
  await seedOrchestratorRecord(id);
  return path;
}

/** Stores the record of a task of a wave, writes its session with `entries` and adds it to the wave's log as `key`. */
export async function writeStartedTask(record: TaskRecord, key: string, entries: object[]): Promise<void> {
  if (!record.wave) throw new Error(`writeStartedTask: the record of task ${key} has no wave`);
  await writeTask(record);
  writeSession(record, entries);
  await appendWaveEvent(record.wave, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
}

/** Stands in for the live runner of the wave `id`, holding its lock; answers the function that ends it. */
export async function liveWaveRunner(id: string): Promise<() => Promise<void>> {
  // Beside the lock, so it goes with the test's home; a name of its own, so an ended runner's file ends no later one.
  const end = `${waveLockPath(id)}.end-${crypto.randomUUID()}`;
  const child = await runnerHolding(waveLockPath(id), id, { ...process.env, FACTORY_FAKE_RUNNER_END: end });
  await until(async () => (await liveWaveRunners(id)).length === 1);
  return async () => {
    writeFileSync(end, "");
    await child.exited;
  };
}

/** Pokes the wave `WAVE()` twice, each time until its runner took the poke: the second look follows a whole first one. */
export async function lookTwice(): Promise<void> {
  for (let look = 0; look < 2; look++) {
    await pokeWave(WAVE());
    await until(() => !existsSync(wavePokePath(WAVE())));
  }
}

/** Writes `entries` as a JSONL session file at `path`, its directory made; answers `path`. */
export function writeJsonl(path: string, entries: readonly object[]): string {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  return path;
}

/** A model call of `cost` dollars as Pi writes it: an assistant message, or a `usage` entry of kind `cache_warm`. */
export function sessionCall(timestamp: string, cost: number, kind: "message" | "cache_warm" = "message"): object {
  const usage = { input: 10, output: 1, cacheRead: 5, cacheWrite: 0, cost: { total: cost } };
  if (kind === "cache_warm") return { type: "usage", kind, timestamp, usage };
  return { type: "message", timestamp, message: { role: "assistant", content: [{ type: "text", text: "ok" }], usage } };
}

/** The session file of the scout of `caller` in `dir`, one model call of `usage`, and its launch's agent record. */
export async function writeScoutSession(dir: string, caller: AgentCaller, usage: Usage): Promise<void> {
  const call = { type: "message", timestamp: "2026-01-01T00:00:00.000Z", message: { role: "assistant", content: [], usage: { ...usage, cost: { total: usage.cost } } } };
  mkdirSync(join(dir, "session"), { recursive: true });
  writeFileSync(join(dir, "session", "0_scout.jsonl"), `${JSON.stringify(call)}\n`);
  await seedAgentRecord(`scout:${basename(dir)}`, "scout", caller, { dir: join(dir, "session"), id: "scout" });
}

/** A scout of `caller` that ran and ended done, its session holding `entries` and its launch recorded; answers its session file. */
export async function endedScout(caller: AgentCaller, repo: string, plan: string | null, createdAt: string, entries: readonly object[]): Promise<string> {
  const id = crypto.randomUUID();
  const dir = scoutDir(caller, id);
  const agent = { tier: "small" as const, model: "test/scout", thinking: null };
  await writeScoutDeclaration(dir, { id, role: "scout", answerContract: null, caller, repo, cwd: repo, concern: "c", params: { writes: ["map/a/b"] }, mapStore: "map", plan, commit: "c", agent, createdAt });
  const path = writeJsonl(join(dir, "session", "0_scout.jsonl"), entries);
  await seedAgentRecord(`scout:${id}`, "scout", caller, { dir: join(dir, "session"), id: "scout" });
  await recordScoutState(dir, "running");
  await recordScoutState(dir, "done");
  return path;
}

/** Counts the reads of a wave's log from now on, until `restore`. */
export function countWaveReads() {
  const folded = spyOn(Log.prototype, "folded");
  return { of: (waveId: string) => folded.mock.contexts.filter((log) => (log as Log).file === wavePath(waveId)).length, restore: () => folded.mockRestore() };
}

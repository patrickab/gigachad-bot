/** What a session's look answers (`lookNotices`) over records on disk, at a set time; no notifier. */
import { afterEach, expect, setSystemTime } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { join } from "node:path";
import { caseTests } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, runnerHolding, TASK_ENTRY, taskId, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { lockFile } from "../base/lock.ts";
import { proofsDir } from "../central-worktree/central.ts";
import { appendArchitectEvent, architectsDir } from "../plan/architect.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlannerEvent, plannerJob, plannersDir, type PlannerEnd } from "../plan/planner.ts";
import { landHooksDir } from "../task/land-hook.ts";
import { recordRunFact } from "../base/run-facts.ts";
import { taskLockPath, tasksDir, writeTask, type TaskRecord } from "../task/tasks.ts";
import { appendWaveEvent, createWave, waveLockPath, wavesDir } from "../wave/wave-store.ts";
import { namespaceNotices } from "../actions/namespaces.ts";
import { lookNotices } from "./notice-look.ts";
import { releaseSendings } from "./notified.ts";
import { BLOCK_GROUP_WINDOW_MS } from "./notify.ts";
import { messagesDir, sendPlanMessage } from "./plan-messages.ts";

useCoreFixture();
const test = caseTests();
afterEach(() => void setSystemTime());

const ORIGIN = "session-a";
const BLOCKED_AT = Date.parse("2026-01-01T00:10:00.000Z");
const WINDOW_END = BLOCKED_AT + BLOCK_GROUP_WINDOW_MS;

const lookAt = (time: number, repo: string | null = null, { hasTree = false, skippedWaves = [], origin = ORIGIN }: { hasTree?: boolean; skippedWaves?: string[]; origin?: string } = {}) => {
  setSystemTime(time);
  const skip = { tasks: new Set<string>(), waves: new Set(skippedWaves), peers: new Set<string>(), scouts: new Set<string>() };
  return lookNotices({ origin, repo, lastTurnAt: null, hasTree, skip }, namespaceNotices);
};

/** Task `n` of `ORIGIN` whose session holds `entries` after its start. */
async function taskWith(n: number, entries: object[]): Promise<TaskRecord> {
  const record = { ...fakeRecord(taskId(n), caseDir), origin: ORIGIN };
  await writeTask(record);
  writeSession(record, [TASK_ENTRY, ...entries]);
  return record;
}

const entry = (customType: string, data: object, time: number) => ({ type: "custom", customType, timestamp: new Date(time).toISOString(), data });

/** A task blocked by the cause every blocked task here shares. */
const blockedTask = (n: number, time: number) =>
  taskWith(n, [
    entry("factory-merge", { ok: false, commit: null, error: "the target is gone", depsSynced: false }, time),
    entry("factory-state", { state: "blocked", round: 1, reason: "merge_failed" }, time),
  ]);

test("a held group of blocked tasks is answered with the time its window ends, and a look at that time delivers it once", async () => {
  const blocked = [await blockedTask(1, BLOCKED_AT), await blockedTask(2, BLOCKED_AT + 60_000)];
  const working = await taskWith(3, [entry("factory-state", { state: "running", round: 1, reason: "start" }, BLOCKED_AT)]);
  const runner = await runnerHolding(taskLockPath(working.id), working.sessionId, { ...process.env, FAKE_RUNNER_END: join(caseDir, "runner-end") });
  try {
    const held = await lookAt(WINDOW_END - 1);
    expect([held.notices, held.lookAgainAt]).toEqual([[], new Date(WINDOW_END).toISOString()]);

    const due = await lookAt(WINDOW_END);
    expect([due.notices.length, due.lookAgainAt]).toEqual([1, null]);
    for (const { id } of blocked) expect(due.notices[0].card.title).toContain(id.slice(0, 8));

    const later = await lookAt(WINDOW_END + 1);
    expect([later.notices, later.lookAgainAt]).toEqual([[], null]);
  } finally {
    runner.kill();
    await runner.exited;
  }
});

test("a test the coder of a task outside waves repeats is told once, from the recorded commands", async () => {
  const working = await taskWith(1, [entry("factory-state", { state: "running", round: 1, reason: "start" }, BLOCKED_AT)]);
  for (let run = 1; run <= 3; run++) {
    await recordRunFact({
      ...{ fact: "command", wave: null, plan: null, task: working.id, agent: null, use: "check", command: "tests", booking: null, exit: 1, limited: true },
      startedAt: new Date(BLOCKED_AT + run * 120_000).toISOString(),
      endedAt: new Date(BLOCKED_AT + run * 120_000 + 90_000).toISOString(),
      usage: { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null },
      tests: [{ name: "tests/slow.test.ts", outcome: "failed" }],
    });
  }
  const runner = await runnerHolding(taskLockPath(working.id), working.sessionId, { ...process.env, FAKE_RUNNER_END: join(caseDir, "runner-end") });
  try {
    const { notices } = await lookAt(BLOCKED_AT + 480_000);
    expect(notices.map(({ card, needsAnswer }) => [card.title.includes("tests/slow.test.ts 3 times"), needsAnswer])).toEqual([[true, true]]);
    expect((await lookAt(BLOCKED_AT + 490_000)).notices).toEqual([]);
  } finally {
    runner.kill();
    await runner.exited;
  }
});

/** A draft plan of the case's brainstorm supervised by `session`; answers its record id. */
async function planOf(planName: string, session: string): Promise<string> {
  const { plan } = (await openBrainstorm(caseDir)).logs;
  const { id, seq } = await plan.add({ plan_name: planName, approved: "no" }, "user");
  // The log names a new record's sessions itself.
  await plan.edit(id, { sessions: [session] }, "factory", seq);
  return id;
}

test("the look of a plan's supervisor answers its due messages once, oldest first, each starting a turn; any other session's answers none", async () => {
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  // Listens for the tool server, so that a send starts no process.
  const toolServer = createServer().listen(socket);
  try {
    const alpha = await planOf("alpha", ORIGIN);
    const beta = await planOf("beta", "session-b");
    for (const text of ["first", "second"]) {
      await sendPlanMessage({ repo: caseDir, from: { kind: "supervisor", session: "session-b", plan: beta }, to: { kind: "plan", plan: alpha }, text });
    }
  } finally {
    toolServer.close();
  }
  // Another repository's corrupt log costs no session its notices.
  writeFileSync(join(messagesDir(), `${encodeURIComponent("/broken")}.jsonl`), "not json\n");

  const toldTo = async (origin: string) => (await lookAt(BLOCKED_AT, null, { origin })).notices;
  expect([await toldTo("session-b"), await toldTo("session-c")]).toEqual([[], []]);
  const told = await toldTo(ORIGIN);
  expect(told.map(({ card, startsTurn, needsAnswer, origin }) => [card.text, startsTurn, needsAnswer, origin])).toEqual([
    ["first", true, false, ORIGIN],
    ["second", true, false, ORIGIN],
  ]);
  expect(await toldTo(ORIGIN)).toEqual([]);
});

/** A planner run of `ORIGIN` on a repository of its own, ended by `end` if given. */
async function plannerRunOn(name: string, end?: PlannerEnd): Promise<string> {
  const repo = join(caseDir, name);
  await appendPlannerEvent(repo, { kind: "run", id: `run-${name}`, plans: [], request: null, origin: ORIGIN });
  if (end !== undefined) await appendPlannerEvent(repo, { kind: "end", id: `run-${name}`, ...end });
  return repo;
}

test("the session that started a planner run is told its end once; while it runs, the work stays open", async () => {
  const goalConflicts = [{ goals: ["goal-a", "goal-b"], conflict: "one removes what the other extends" }];
  await plannerRunOn("done", { state: "done", result: { summary: "unlinked two goals", proposals: [], goal_conflicts: goalConflicts } });
  await plannerRunOn("failed", { state: "failed", error: "no reading folder" });
  await plannerRunOn("interrupted");
  const { lock } = plannerJob.files(await plannerRunOn("running"));
  await lockFile(lock, "held by the test");

  expect((await lookAt(BLOCKED_AT, null, { origin: "session-b" })).notices).toEqual([]);
  const look = await lookAt(BLOCKED_AT);
  const told = new Map(look.notices.map((notice) => [notice.key, notice]));
  expect([...told.keys()].toSorted()).toEqual(["planner:run-done", "planner:run-failed", "planner:run-interrupted"]);
  expect(told.get("planner:run-done")!.brief).toContain("one removes what the other extends");
  expect(told.get("planner:run-failed")!.brief).toContain("no reading folder");
  expect(look.hasOpenWork).toBe(true);
  expect((await lookAt(BLOCKED_AT + 1)).notices).toEqual([]);
});

test("a session that looks after another started a run in the repository still hears of its own", async () => {
  const goalConflicts = [{ goals: ["goal-a", "goal-b"], conflict: "one removes what the other extends" }];
  const repo = await plannerRunOn("done", { state: "done", result: { summary: "unlinked two goals", proposals: [], goal_conflicts: goalConflicts } });
  await appendPlannerEvent(repo, { kind: "run", id: "run-cut-off", plans: [], request: null, origin: ORIGIN });
  await appendPlannerEvent(repo, { kind: "run", id: "run-of-b", plans: [], request: null, origin: "session-b" });
  await lockFile(plannerJob.files(repo).lock, "held by the test");

  const { notices } = await lookAt(BLOCKED_AT);
  expect(notices.map((notice) => notice.key).toSorted()).toEqual(["planner:run-cut-off", "planner:run-done"]);
  expect(notices.find((notice) => notice.key === "planner:run-done")!.brief).toContain("one removes what the other extends");
});

const CREATED_AT = "2026-01-01T00:00:00.000Z";
const sharedDirs = () => [tasksDir(), wavesDir(), proofsDir(), landHooksDir(), architectsDir(), plannersDir()];
const watchedSharedDirs = async (repo: string | null = null) => {
  const { watch } = await lookAt(BLOCKED_AT, repo);
  return sharedDirs().filter((dir) => watch.dirs.includes(dir));
};

// Each writes one piece of work of the session `origin`, on the repository every case shares.
const kindsOfWork: [string, (origin: string) => Promise<unknown>][] = [
  ["task", async (origin) => writeTask({ ...fakeRecord(taskId(1), caseDir), origin })],
  ["wave", (origin) => waveOf(origin, null)],
  [
    "scout",
    (origin) => {
      const caller = { kind: "session" as const, id: origin };
      return writeScoutDeclaration(scoutDir(caller, taskId(1)), { id: taskId(1), caller, repo: caseDir, cwd: caseDir, concern: "how a works", questions: [], mapStore: "app", plan: null, writes: [], length: "normal", commit: "abc", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt: CREATED_AT });
    },
  ],
  [
    "proof",
    async (origin) => {
      const declaration = { repo: caseDir, branch: "main", commit: "0".repeat(40), origin };
      mkdirSync(proofsDir(), { recursive: true });
      writeFileSync(join(proofsDir(), `${taskId(1)}.jsonl`), `${JSON.stringify({ seq: 1, at: CREATED_AT, by: "factory", op: "add", id: "proof-1", data: declaration })}\n`);
    },
  ],
  ["plan turn", (origin) => appendArchitectEvent("app/plan-watch", { kind: "turn", id: taskId(1), origin })],
  ["planner run", (origin) => appendPlannerEvent(caseDir, { kind: "run", id: taskId(1), plans: [], request: null, origin })],
];

/** An open wave held by this process, as by a live runner: no look retries it. */
async function waveOf(origin: string | null, plan: string | null, n = 1): Promise<void> {
  await createWave({ id: taskId(n), repo: caseDir, tag: "team/w", plan, title: "a wave", request: "", branch: "wave-1", target: "main", base: "0".repeat(40), contracts: [], origin, createdAt: CREATED_AT, overrides: {} });
  await lockFile(waveLockPath(taskId(n)), "held by the test");
}

for (const [kind, writeWorkOf] of kindsOfWork) {
  test(`a look names the shared folders not for a session when the ${kind} is another's`, async () => {
    await writeWorkOf("session-b");
    expect(await watchedSharedDirs()).toEqual([]);
  });
  test(`a look names the shared folders for a session with an own ${kind}`, async () => {
    await writeWorkOf(ORIGIN);
    expect(await watchedSharedDirs()).toEqual(sharedDirs());
  });
}

/** A wave of `origin` merged at `mergedAt`. */
async function mergedWaveOf(origin: string, plan: string | null, n: number, mergedAt: string): Promise<void> {
  await waveOf(origin, plan, n);
  await appendWaveEvent(taskId(n), { at: mergedAt, kind: "stage", stage: "merged", reason: null });
}

/** A time a look at `BLOCKED_AT` no longer lists final waves of. */
const LONG_AGO = "2025-12-01T00:00:00.000Z";

async function brainstormOf(origin: string): Promise<void> {
  await openBrainstorm(caseDir);
  await markBrainstormSession(origin, caseDir);
}

const ownWorkOnlyTheTreeShows: [string, () => Promise<void>][] = [
  ["a brainstorm", () => brainstormOf(ORIGIN)],
  ["a wave that ended long ago", () => mergedWaveOf(ORIGIN, null, 1, LONG_AGO)],
];
for (const [kind, writeWork] of ownWorkOnlyTheTreeShows) {
  test(`a look without the tree names the shared folders for a session with only ${kind}`, async () => {
    await writeWork();
    expect(await watchedSharedDirs()).toEqual(sharedDirs());
  });
}

/** A land hook `origin` declared, held by this process as by its live runner. */
async function runningLandHookOf(origin: string): Promise<void> {
  const declaration = { repo: caseDir, branch: "main", commit: "0".repeat(40), plan: null, origin, commands: [["true"]], pushError: null };
  mkdirSync(landHooksDir(), { recursive: true });
  writeFileSync(join(landHooksDir(), `${taskId(1)}.json`), JSON.stringify(declaration));
  await lockFile(join(landHooksDir(), `${taskId(1)}.runner.lock`), "held by the test");
}

const landHookOwners: [string, string, boolean][] = [
  ["the session's own is", ORIGIN, true],
  ["another session's is not", "session-b", false],
];
for (const [owner, origin, isOpenWork] of landHookOwners) {
  test(`a running land hook of ${owner} open work`, async () => {
    await runningLandHookOf(origin);
    expect((await lookAt(BLOCKED_AT)).hasOpenWork).toBe(isOpenWork);
  });
}

type Look = Awaited<ReturnType<typeof lookNotices>>;

/** What a look answers whether or not it builds the tree; a claim's ids are its own. */
function answerBesidesTree({ tree: _tree, watch, notices, retries, ...rest }: Look) {
  const toldOf = ({ sendings: _sendings, ...told }: Look["notices"][number]) => told;
  return { ...rest, dirs: watch.dirs, notices: notices.map(toldOf), retries: retries.map((retry) => ({ ...retry, notice: toldOf(retry.notice) })) };
}

test("a look without the tree answers what one with it does, but the tree and the brainstorm's folder", async () => {
  const plan = "app/plan-watch";
  // The wave index drops, at each write, the waves that ended long before the time of that write.
  setSystemTime(BLOCKED_AT);
  await blockedTask(1, BLOCKED_AT - BLOCK_GROUP_WINDOW_MS);
  await taskWith(2, [entry("factory-state", { state: "running", round: 1, reason: "start" }, BLOCKED_AT)]);
  await waveOf(ORIGIN, plan, 3);
  await mergedWaveOf(ORIGIN, plan, 4, CREATED_AT);
  await mergedWaveOf(ORIGIN, null, 5, CREATED_AT);
  await mergedWaveOf(ORIGIN, null, 6, LONG_AGO);
  await appendArchitectEvent(plan, { kind: "turn", id: taskId(7), origin: ORIGIN });
  await appendArchitectEvent(plan, { kind: "end", id: taskId(7), state: "failed", error: "no slot" });
  await brainstormOf(ORIGIN);

  /** A look of each kind at the same work: the claims of the first are given back. */
  const lookBothWays = async () => {
    const drawn = await lookAt(BLOCKED_AT, null, { hasTree: true, skippedWaves: [taskId(5)] });
    await releaseSendings([...drawn.notices, ...drawn.retries.map((retry) => retry.notice)].flatMap(({ sendings }) => sendings));
    const undrawn = await lookAt(BLOCKED_AT, null, { skippedWaves: [taskId(5)] });
    expect(answerBesidesTree(undrawn)).toEqual(answerBesidesTree(drawn));
    expect([undrawn.tree, undrawn.watch.brainstorm]).toEqual([null, null]);
    expect([drawn.tree?.waves.length, drawn.watch.brainstorm]).toEqual([2, expect.any(String)]);
    return undrawn;
  };

  const retrying = await lookBothWays();
  expect(retrying.retries.map((retry) => retry.id)).toEqual([taskId(2)]);
  const telling = await lookBothWays();
  const keys = telling.notices.map((notice) => notice.key.split(":").slice(0, 2).join(":"));
  expect(keys).toEqual(expect.arrayContaining([`task:${taskId(1)}`, `wave:${taskId(4)}`, `architect:${plan}`]));
  expect(telling.settled.waves.toSorted()).toEqual([taskId(4), taskId(5)]);
});

test("a look names the shared folders for a session an origin-less plan wave of its repository reports to", async () => {
  await waveOf(null, "app/plan-watch");
  expect(await watchedSharedDirs(join(caseDir, "elsewhere"))).toEqual([]);
  expect(await watchedSharedDirs(caseDir)).toEqual(sharedDirs());
});

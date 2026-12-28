/**
 * Who is in which message pool (`message-kinds.ts`, `coder-kind.ts`), over two linked plans whose records, stores and waves a case writes
 * by hand in the wave fixture's home. Seats, members and standings are asked of the kinds as the tool server's host does.
 */
import { expect } from "bun:test";
import { mkdirSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import type { SessionId } from "harness-bridge";
import type { Address, MessageId, PoolMessage } from "harness-bridge/message-pools";
import { recordAgentLaunch, recordSessionThread, type AgentCaller } from "../agents/agent-runs.ts";
import { parsePool, parsePost, poolName, postAddress, type PoolKind } from "../agents/messages.ts";
import { threadRecordPath } from "../agents/tool-server.ts";
import type { WaveDeclaration } from "../answers.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { unlockFile } from "../base/lock.ts";
import { writeAtomic } from "../base/util.ts";
import { removeTask, tasksDir, writeTask, type TaskRecord } from "../task/tasks.ts";
import { orchestratorHome } from "../wave/orchestrator.ts";
import { appendWaveEvent, createWave, lockWave, readWave, removeWave, waveLockPath } from "../wave/wave-store.ts";
import { addGoal, caseDir, declaration, editGoal, makeUnreadable, setState, taskRecord, useWaveFixture } from "../wave/wave-test-kit.ts";
import { markBrainstormSession, openBrainstorm } from "./brainstorm.ts";
import { MESSAGE_KINDS, supervisorIn } from "./message-kinds.ts";
import { appendPlanEvent } from "./plan-state.ts";
import { appendPlannerEvent } from "./planner.ts";
import { architectKindWith, waveKindWith } from "./run-kinds.ts";

const test = useWaveFixture();

const kindOf = (pool: string): PoolKind => MESSAGE_KINDS.find((kind) => kind.name === parsePool(pool)!.kind)!;
const orchestrator = (wave: string) => postAddress({ role: "orchestrator", wave });
const supervisor = (session: string) => postAddress({ role: "supervisor", session });
const ownPool = (wave: string) => poolName({ kind: "orchestrator", wave });
const wavePool = (wave: string) => poolName({ kind: "wave", wave });
const planPool = (plan: string) => poolName({ kind: "plan", plan });

const standing = (pool: string, address: Address) => kindOf(pool).standing(pool, address);
const seats = async (session: string) => (await Promise.all(MESSAGE_KINDS.map((kind) => kind.seatsOf(session as SessionId)))).flat();
const poolsOf = async (session: string) => (await seats(session)).map((seat) => seat.pool.name).sort();
const memberAddresses = async (pool: string, viewer: Address) => (await kindOf(pool).members(pool, viewer)).map((member) => member.address).sort();

/** One brainstorm with the started plans a case writes. */
class World {
  private waveCount = 0;
  private constructor(readonly repo: string) {}

  static async create(): Promise<World> {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const repo = join(caseDir, "repo");
    mkdirSync(repo);
    await openBrainstorm(repo);
    return new World(repo);
  }

  async plan(planName: string, session = `session-of-${planName}`): Promise<string> {
    const { logs } = await openBrainstorm(this.repo);
    const store = `${basename(this.repo)}/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo: this.repo, planName, branch: planName, worktree: this.repo, target: "main", brainstormRepo: this.repo, origin: null });
    const { id } = await logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
    await logs.plan.edit(id, { factory_plans: [store], sessions: [session] }, "factory", (await logs.plan.get(id))!.seq);
    await markBrainstormSession(session, this.repo);
    return id;
  }

  async supervise(plan: string, sessions: string[]): Promise<void> {
    const { logs } = await openBrainstorm(this.repo);
    await logs.plan.edit(plan, { sessions }, "factory", (await logs.plan.get(plan))!.seq);
  }

  /** An orchestrated wave of the plan, one second after the wave before it. */
  async wave(planName: string, goals: string[], overrides: Partial<WaveDeclaration> = {}): Promise<string> {
    const id = crypto.randomUUID();
    const createdAt = `2026-01-01T00:00:${String(++this.waveCount).padStart(2, "0")}.000Z`;
    await createWave(declaration(id, { repo: this.repo, plan: `${basename(this.repo)}/${planName}`, tag: `${planName}/w${this.waveCount}`, goal: "a goal", specifications: goals, createdAt, ...overrides }));
    return id;
  }

  end(wave: string, stage: "merged" | "cancelled") {
    return appendWaveEvent(wave, { kind: "stage", stage, reason: null });
  }

  /** A thread of the wave's orchestrator; the last one started is the one in charge. */
  async orchestratorThread(wave: string, session: string): Promise<string> {
    const { dir, sessionId } = orchestratorHome(wave);
    mkdirSync(dir, { recursive: true });
    await recordSessionThread({ dir, id: sessionId }, session as SessionId);
    return this.thread(session, "orchestrator", { [AGENT_VALUE.orchestratorWave]: wave });
  }

  async thread(session: string, role: string, values: Record<string, string>): Promise<string> {
    await writeAtomic(threadRecordPath(session), JSON.stringify({ role, values, systemPrompt: "", startedAt: 0, workspace: this.repo }));
    return session;
  }

  /**
   * Plan `a`: goal 1. Plan `b`: goal 2 after it, still without a wave, and goal 3 after that. Plan `c`: an unlinked goal.
   */
  static async chain() {
    const world = await World.create();
    const [planA, planB, planC] = [await world.plan("a"), await world.plan("b"), await world.plan("c")];
    const first = await addGoal(world.repo, "a");
    const middle = await addGoal(world.repo, "b", [first]);
    const last = await addGoal(world.repo, "b", [middle]);
    const other = await addGoal(world.repo, "c");
    const waves = { first: await world.wave("a", [first]), last: await world.wave("b", [last]), other: await world.wave("c", [other]) };
    return { world, planA, planB, planC, goals: { first, middle, last, other }, waves };
  }
}

test("orchestrators of a chain across plans share their plan pools, an unlinked one does not", async () => {
  const { world, planA, planB, planC, waves } = await World.chain();
  const linked = [orchestrator(waves.first), orchestrator(waves.last)].sort();
  for (const plan of [planA, planB]) {
    expect(await memberAddresses(planPool(plan), orchestrator(waves.first))).toEqual(linked);
    expect(await standing(planPool(plan), orchestrator(waves.last))).toEqual({ state: "member" });
    expect(await standing(planPool(plan), orchestrator(waves.other))).toEqual({ state: "unknown" });
  }
  await world.orchestratorThread(waves.first, "thread-first");
  await world.orchestratorThread(waves.other, "thread-other");
  expect(await poolsOf("thread-first")).toEqual([ownPool(waves.first), planPool(planA), planPool(planB), wavePool(waves.first)].sort());
  expect(await poolsOf("thread-other")).toEqual([ownPool(waves.other), planPool(planC), wavePool(waves.other)].sort());
});

test("a new link and a new supervising session change the next answers", async () => {
  const { world, planA, planC, goals, waves } = await World.chain();
  await world.orchestratorThread(waves.other, "thread-other");
  await editGoal(world.repo, goals.other, { after: [goals.first] });
  expect(await memberAddresses(planPool(planA), orchestrator(waves.other))).toContain(orchestrator(waves.other));
  expect(await poolsOf("thread-other")).toContain(planPool(planA));
  expect(await poolsOf("thread-other")).toContain(planPool(planC));

  const repositoryPool = poolName({ kind: "repository", repo: world.repo });
  expect(await supervisorIn(ownPool(waves.first))).toBe("session-of-a");
  expect(await poolsOf("session-of-a")).toEqual([ownPool(waves.first), repositoryPool].sort());
  await world.supervise(planA, ["session-new", "session-of-a"]);
  expect(await supervisorIn(ownPool(waves.first))).toBe("session-new");
  expect(await supervisorIn(`coder/${waves.first}/some-task`)).toBe("session-new");
  expect(await poolsOf("session-of-a")).toEqual([]);
  expect(await poolsOf("session-new")).toEqual([ownPool(waves.first), repositoryPool].sort());
  expect(await standing(repositoryPool, supervisor("session-of-a"))).toEqual({ state: "ended", inCharge: supervisor("session-new") });
});

test("a wave without a supervised plan is supervised by the session that declared it", async () => {
  const { world, planA, waves } = await World.chain();
  await world.supervise(planA, []);
  expect(await supervisorIn(ownPool(waves.first))).toBe("session-0");
  const withoutSession = await world.wave("a", [], { origin: null });
  expect(await supervisorIn(ownPool(withoutSession))).toBeNull();
  const address = postAddress({ role: "supervisor", pool: ownPool(withoutSession) });
  expect(await memberAddresses(ownPool(withoutSession), orchestrator(withoutSession))).toContain(address);
});

test("a lone task is supervised by the session that declared it, a removed one by nobody, an unreadable one rejects", async () => {
  const { world } = await World.chain();
  const record = { ...taskRecord(world.repo, "lone", 1), wave: null, origin: "session-of-task" };
  const pool = poolName({ kind: "coder", task: record.id });
  await writeTask(record);
  expect(await supervisorIn(pool)).toBe("session-of-task");
  await writeFile(join(tasksDir(), `${record.id}.json`), "{");
  await expect(supervisorIn(pool)).rejects.toThrow();
  await removeTask(record.id);
  expect(await supervisorIn(pool)).toBeNull();
});

test("a supervisor keeps a seat for its finished lone task, whose coder is listed on query only", async () => {
  const { world } = await World.chain();
  const lone = (key: string, n: number) => ({ ...taskRecord(world.repo, key, n), wave: null, origin: "session-of-tasks" });
  const [finished, running] = [lone("finished", 1), lone("running", 2)];
  for (const record of [finished, running]) await writeTask(record);
  setState("finished", "done");
  setState("running", "running");

  const pools = [finished, running].map((record) => poolName({ kind: "coder", task: record.id }));
  expect(await poolsOf("session-of-tasks")).toEqual([...pools].sort());
  const isCoderListedOnQueryOnly = pools.map(async (pool) => {
    const members = await kindOf(pool).members(pool, postAddress({ role: "supervisor", pool }));
    return members.find((member) => parsePost(member.address)?.role === "coder")?.isListedOnQueryOnly === true;
  });
  expect(await Promise.all(isCoderListedOnQueryOnly)).toEqual([true, false]);
});

test("a merged or cancelled wave is ended, with the orchestrator that took over its goal in charge", async () => {
  const { world, planA, goals, waves } = await World.chain();
  await world.orchestratorThread(waves.first, "thread-first");
  await world.end(waves.first, "cancelled");
  const successor = await world.wave("a", [goals.first]);
  await world.end(waves.last, "merged");
  for (const pool of [planPool(planA), ownPool(waves.first)]) {
    expect(await standing(pool, orchestrator(waves.first))).toEqual({ state: "ended", inCharge: orchestrator(successor) });
  }
  expect(await standing(planPool(planA), orchestrator(waves.last))).toEqual({ state: "ended", inCharge: null });
  expect(await memberAddresses(planPool(planA), orchestrator(successor))).toEqual([orchestrator(successor)]);
  expect(await poolsOf("thread-first")).toEqual([]);
  expect(await standing(ownPool(waves.first), postAddress({ role: "supervisor", pool: ownPool(waves.first) }))).toEqual({ state: "member" });
});

test("a replaced orchestrator thread and a scout have no seat", async () => {
  const { world, waves } = await World.chain();
  await world.orchestratorThread(waves.first, "thread-replaced");
  await world.orchestratorThread(waves.first, "thread-now");
  const orchestratorValues = { [AGENT_VALUE.orchestratorWave]: waves.first };
  await world.thread("thread-scout", "scout", orchestratorValues);
  for (const session of ["thread-replaced", "thread-scout"]) expect(await poolsOf(session)).toEqual([]);
  expect(await poolsOf("thread-now")).toContain(ownPool(waves.first));
});

test("the planner is a member of its repository's pool, and has a seat while its run lasts", async () => {
  const { world, waves } = await World.chain();
  const pool = poolName({ kind: "repository", repo: world.repo });
  const planner = postAddress({ role: "planner", repo: world.repo });
  await world.thread("thread-planner", "planner", { [AGENT_VALUE.plannerRepo]: world.repo, [AGENT_VALUE.plannerRun]: "run-1" });
  await appendPlannerEvent(world.repo, { kind: "run", id: "run-1", plans: [], request: null, origin: null });
  expect(await poolsOf("thread-planner")).toEqual([pool]);
  await appendPlannerEvent(world.repo, { kind: "end", id: "run-1", state: "failed", error: "it broke" });
  expect(await poolsOf("thread-planner")).toEqual([]);
  expect(await standing(pool, planner)).toEqual({ state: "member" });

  await world.end(waves.other, "cancelled");
  expect(await memberAddresses(pool, planner)).toEqual([planner, supervisor("session-of-a"), supervisor("session-of-b")].sort());
  expect(await standing(pool, supervisor("session-of-c"))).toEqual({ state: "ended", inCharge: null });
});

test("whoever has a seat is a member, and every member stands as one", async () => {
  const { world, waves } = await World.chain();
  const sessions = ["session-of-a", "session-of-b", "session-of-c"];
  for (const wave of Object.values(waves)) sessions.push(await world.orchestratorThread(wave, `thread-${wave}`));
  for (const session of sessions) {
    const ownSeats = await seats(session);
    expect(ownSeats).not.toEqual([]);
    for (const { pool, address } of ownSeats) {
      const addresses = await memberAddresses(pool.name, address);
      expect(addresses).toContain(address);
      for (const member of addresses) expect(await standing(pool.name, member)).toEqual({ state: "member" });
    }
  }
});

test("a supervisor keeps its seat in a repository without open waves after it opened another brainstorm", async () => {
  const world = await World.create();
  await world.plan("draft", "session-moved");
  const otherRepo = join(caseDir, "other");
  mkdirSync(otherRepo);
  await markBrainstormSession("session-moved", otherRepo);
  const pool = poolName({ kind: "repository", repo: world.repo });
  expect(await memberAddresses(pool, supervisor("session-moved"))).toContain(supervisor("session-moved"));
  expect(await poolsOf("session-moved")).toEqual([pool]);
});

test("only the supervisor is above its orchestrator", async () => {
  const { waves } = await World.chain();
  const pool = ownPool(waves.first);
  const aboveFor = async (viewer: Address) => (await kindOf(pool).members(pool, viewer)).filter((member) => member.isAboveViewer).map((member) => member.address);
  const address = postAddress({ role: "supervisor", pool });
  expect(await aboveFor(orchestrator(waves.first))).toEqual([address]);
  expect(await aboveFor(address)).toEqual([]);
});

test("a wave that cannot be read rejects instead of shortening the answer", async () => {
  const { planA, waves } = await World.chain();
  makeUnreadable(waves.last);
  await expect(memberAddresses(planPool(planA), orchestrator(waves.first))).rejects.toThrow();
  await expect(standing(ownPool(waves.last), orchestrator(waves.last))).rejects.toThrow();
  await expect(supervisorIn(ownPool(waves.last))).rejects.toThrow();
  // The fixture lists every wave after the case.
  await removeWave(waves.last);
});

const coder = (wave: string, key: string) => postAddress({ role: "coder", wave, key });
const coderPool = (wave: string, key: string) => poolName({ kind: "coder", wave, key });
const poolSupervisor = (pool: string) => postAddress({ role: "supervisor", pool });
const coderPoolsOf = async (session: string) => (await poolsOf(session)).filter((pool) => pool.startsWith("coder/"));

/** Declares the `n`th task of the case in `wave`. */
async function declareTask(world: World, wave: string, key: string, n: number): Promise<TaskRecord> {
  const record = { ...taskRecord(world.repo, key, n), wave };
  await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key, title: record.title, after: [], request: `do ${key}`, id: record.id }] });
  return record;
}

async function startTask(record: TaskRecord, wave: string, key: string): Promise<void> {
  await writeTask(record);
  await appendWaveEvent(wave, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
}

async function coderThread(world: World, record: TaskRecord, session: string, role = "coder"): Promise<string> {
  await recordSessionThread({ dir: record.sessionDir, id: record.sessionId }, session as SessionId);
  return world.thread(session, role, { [AGENT_VALUE.taskId]: record.id });
}

/** Seats, members and standing of a pool with the coder `post` and `partner`, whose sessions are given; a coder not started has none. */
type PrivatePool = { pool: string; post: Address; partner: Address; coderSession?: string; partnerSession: string };

async function expectMembers({ pool, post, partner, coderSession, partnerSession }: PrivatePool, isListedOnQueryOnly = false): Promise<void> {
  const members = await kindOf(pool).members(pool, post);
  expect(members.map((member) => [member.address, member.isAboveViewer, member.isListedOnQueryOnly ?? false])).toEqual([[partner, true, false], [post, false, isListedOnQueryOnly]]);
  expect((await kindOf(pool).members(pool, partner)).some((member) => member.isAboveViewer)).toBe(false);
  for (const address of [post, partner]) expect(await standing(pool, address)).toEqual({ state: "member" });
  expect(await coderPoolsOf(partnerSession)).toContain(pool);
  if (coderSession !== undefined) expect(await kindOf(pool).seatsOf(coderSession as SessionId)).toMatchObject([{ pool: { name: pool }, address: post }]);
}

async function expectCoderEnded({ pool, post, coderSession, partnerSession }: PrivatePool, inCharge: Address | null): Promise<void> {
  expect(await standing(pool, post)).toEqual({ state: "ended", inCharge });
  expect(await memberAddresses(pool, post)).toEqual([]);
  expect(await coderPoolsOf(partnerSession)).not.toContain(pool);
  if (coderSession !== undefined) expect(await seats(coderSession)).toEqual([]);
}

for (const isOrchestrated of [true, false]) {
  test(`the coder of a wave ${isOrchestrated ? "with" : "without"} an orchestrator is a member until it is done, dropped or deleted`, async () => {
    const { world, goals } = await World.chain();
    const wave = await world.wave("a", [goals.first], isOrchestrated ? {} : { goal: undefined });
    const partnerSession = isOrchestrated ? await world.orchestratorThread(wave, "thread-orchestrator") : "session-of-a";
    const poolOf = (key: string): PrivatePool => {
      const pool = coderPool(wave, key);
      return { pool, post: coder(wave, key), partner: isOrchestrated ? orchestrator(wave) : poolSupervisor(pool), partnerSession };
    };
    const [built, dropped, deleted] = [poolOf("built"), poolOf("dropped"), poolOf("deleted")];

    const record = await declareTask(world, wave, "built", 1);
    await expectMembers(built);
    await startTask(record, wave, "built");
    built.coderSession = await coderThread(world, record, "thread-coder");
    await expectMembers(built);
    for (const state of ["running", "waiting_answer", "reviewing", "blocked", "merging"]) {
      setState("built", state);
      await expectMembers(built);
    }
    setState("built", "cancelled");
    await expectMembers(built, true);
    setState("built", "done");
    await expectCoderEnded(built, built.partner);
    expect(await standing(built.pool, built.partner)).toEqual({ state: "member" });

    await declareTask(world, wave, "dropped", 2);
    await appendWaveEvent(wave, { kind: "tasks", tasks: [], dropped: ["dropped"] });
    await expectCoderEnded(dropped, dropped.partner);

    const deletedRecord = await declareTask(world, wave, "deleted", 3);
    await startTask(deletedRecord, wave, "deleted");
    setState("deleted", "blocked");
    await expectMembers(deleted);
    await removeTask(deletedRecord.id);
    await expectCoderEnded(deleted, deleted.partner);

    const open = poolOf("open");
    await declareTask(world, wave, "open", 4);
    await world.end(wave, "cancelled");
    await expectCoderEnded(open, isOrchestrated ? null : open.partner);
    await removeWave(wave);
    await expectCoderEnded(open, null);
    expect(await standing(open.pool, open.partner)).toEqual({ state: "unknown" });
  });
}

test("the coder of a lone task stays a member once finished, listed on query only, until the task is deleted", async () => {
  const world = await World.create();
  const record = { ...taskRecord(world.repo, "lone", 1), wave: null, origin: "session-of-task" };
  await writeTask(record);
  const pool = poolName({ kind: "coder", task: record.id });
  const coderSession = await coderThread(world, record, "thread-documenter", "documenter");
  const lone = { pool, post: postAddress({ role: "coder", task: record.id }), partner: poolSupervisor(pool), coderSession, partnerSession: "session-of-task" };
  await expectMembers(lone);
  for (const state of ["waiting_answer", "merging", "blocked"]) {
    setState("lone", state);
    await expectMembers(lone);
  }
  for (const state of ["cancelled", "done"]) {
    setState("lone", state);
    await expectMembers(lone, true);
  }
  await removeTask(record.id);
  await expectCoderEnded(lone, null);
});

test("two coders of a wave have pools of their own, and their orchestrator tells them apart", async () => {
  const { world, waves } = await World.chain();
  const wave = waves.first;
  await world.orchestratorThread(wave, "thread-orchestrator");
  for (const [index, key] of ["a", "b"].entries()) {
    const record = await declareTask(world, wave, key, index + 1);
    await startTask(record, wave, key);
    await coderThread(world, record, `thread-${key}`);
  }
  setState("b", "waiting_answer");
  expect(await poolsOf("thread-a")).toEqual([coderPool(wave, "a"), wavePool(wave)]);
  expect(await poolsOf("thread-b")).toEqual([coderPool(wave, "b"), wavePool(wave)]);
  expect(await memberAddresses(coderPool(wave, "a"), coder(wave, "a"))).toEqual([coder(wave, "a"), orchestrator(wave)].sort());
  expect(await standing(coderPool(wave, "a"), coder(wave, "b"))).toEqual({ state: "unknown" });
  expect(await standing(coderPool(wave, "never-declared"), coder(wave, "never-declared"))).toEqual({ state: "unknown" });

  expect(await coderPoolsOf("thread-orchestrator")).toEqual([coderPool(wave, "a"), coderPool(wave, "b")]);
  expect(await coderPoolsOf("session-of-a")).toEqual([]);
  const members = await kindOf(coderPool(wave, "b")).members(coderPool(wave, "b"), orchestrator(wave));
  expect(members.find((member) => member.address === coder(wave, "b"))).toMatchObject({ name: "b", detail: "feat: Task b (waiting_answer)" });
});

test("a coder in a Pi of its own has the coder's seat only, a replaced coder thread none", async () => {
  const { world, planA, waves } = await World.chain();
  const record = await declareTask(world, waves.first, "own", 1);
  await startTask(record, waves.first, "own");
  await world.supervise(planA, [record.sessionId]);
  expect(await poolsOf(record.sessionId)).toEqual([coderPool(waves.first, "own"), wavePool(waves.first)]);

  await coderThread(world, record, "thread-replaced");
  await coderThread(world, record, "thread-now");
  expect(await poolsOf("thread-replaced")).toEqual([]);
  expect(await poolsOf("thread-now")).toEqual([coderPool(waves.first, "own"), wavePool(waves.first)]);
});

test("an orchestrator's question, its answer and its return are recorded in the wave's log once", async () => {
  const { waves } = await World.chain();
  const wave = waves.first;
  const pool = ownPool(wave);
  const [asker, answerer] = [orchestrator(wave), postAddress({ role: "supervisor", pool })];
  const id = (text: string) => text as MessageId;
  const message = { pool, at: "2026-01-01T00:00:00.000Z", text: "Which branch?" };
  const messages: PoolMessage[] = [
    { ...message, id: id("q1"), from: asker, to: answerer, kind: "question", default: null },
    { ...message, id: id("m1"), from: answerer, to: asker, kind: "answer", question: id("q1") },
    { ...message, id: id("q2"), from: asker, to: answerer, kind: "question", default: "main" },
    { ...message, id: id("m2"), from: answerer, to: asker, kind: "returned", original: id("q2"), inCharge: null },
    { ...message, id: id("m3"), from: answerer, to: asker, kind: "message" },
  ];
  // Held as a live runner would: a poke starts no process.
  await lockWave(wave);
  try {
    for (const stored of [...messages, ...messages]) await kindOf(pool).onStored!(stored);
  } finally {
    await unlockFile(waveLockPath(wave));
  }
  const recorded = (await readWave(wave)).events.map((event) => (event.kind === "note" ? { asked: event.message } : { [event.kind]: "question" in event ? event.question : null }));
  expect(recorded).toEqual([{ asked: "q1" }, { answered: "q1" }, { asked: "q2" }, { answered: "q2" }]);

  await removeWave(wave);
  await kindOf(pool).onStored!(messages[0]!);
});

test("what a person says closes a question from before the pools, a plain message does not", async () => {
  const { waves } = await World.chain();
  const wave = waves.first;
  const pool = ownPool(wave);
  await appendWaveEvent(wave, { kind: "note", by: "orchestrator", taskId: null, text: "Which branch?" });
  const message = { id: "m1" as MessageId, pool, at: "2026-01-01T00:00:00.000Z", text: "main", from: postAddress({ role: "supervisor", pool }), to: orchestrator(wave), kind: "message" } as const;
  const closings = async () => (await readWave(wave)).events.filter((event) => event.kind === "answered").length;
  await lockWave(wave);
  try {
    await kindOf(pool).onStored!(message);
    expect(await closings()).toBe(0);
    await kindOf(pool).onStored!({ ...message, data: { author: "owner" } });
    expect(await closings()).toBe(1);
  } finally {
    await unlockFile(waveLockPath(wave));
  }
});

/** A thread that `caller` launched as `role`, with its record. */
async function launchedThread(world: World, caller: AgentCaller, role: "reviewer" | "architect", session: string, values: Record<string, string>): Promise<SessionId> {
  const dir = join(caseDir, "runs", session);
  mkdirSync(dir, { recursive: true });
  await recordAgentLaunch({ handle: `${role}:${caller.id}`, role, caller, session: { dir, id: `run-${session}` }, at: "2026-01-01T00:00:00.000Z" });
  await recordSessionThread({ dir, id: `run-${session}` }, session as SessionId);
  return (await world.thread(session, role, values)) as SessionId;
}

test("a wave's coders and running reviewers reach each other, and its orchestrator the reviewers", async () => {
  const { world, waves } = await World.chain();
  const wave = waves.first;
  const pool = poolName({ kind: "wave", wave });
  const [first, second] = [await declareTask(world, wave, "a", 1), await declareTask(world, wave, "b", 2)];
  await startTask(first, wave, "a");
  await startTask(second, wave, "b");
  const running = new Set<SessionId>();
  const kind = waveKindWith(async (thread) => running.has(thread));
  const reviewer = await launchedThread(world, { kind: "wave", id: wave }, "reviewer", "thread-reviewer", { [AGENT_VALUE.reviewWave]: wave, [AGENT_VALUE.reviewTask]: first.id });
  running.add(reviewer);
  const membersFor = async (viewer: Address) => (await kind.members(pool, viewer)).map(({ address }) => address);

  expect(await membersFor(coder(wave, "a"))).toEqual([coder(wave, "a"), coder(wave, "b"), reviewer]);
  expect(await membersFor(reviewer)).toEqual([orchestrator(wave), coder(wave, "a"), coder(wave, "b"), reviewer]);
  expect(await membersFor(orchestrator(wave))).toEqual([orchestrator(wave), reviewer]);
  expect((await kind.members(pool, reviewer)).some((member) => member.isAboveViewer)).toBe(false);
  expect(await kind.seatsOf(reviewer)).toMatchObject([{ pool: { name: pool }, address: reviewer }]);
  for (const address of [orchestrator(wave), coder(wave, "a"), coder(wave, "b")]) expect(await kind.standing(pool, address)).toEqual({ state: "member" });
  expect(await kind.standing(pool, reviewer)).toEqual({ state: "member", isReachedInTurnOnly: true });

  setState("b", "blocked");
  expect(await kind.members(pool, coder(wave, "a"))).toContainEqual(expect.objectContaining({ address: coder(wave, "b"), detail: "feat: Task b (blocked)" }));

  running.delete(reviewer);
  setState("b", "done");
  const ended = { state: "ended" as const, inCharge: orchestrator(wave) };
  expect(await membersFor(coder(wave, "a"))).toEqual([coder(wave, "a")]);
  expect([await kind.standing(pool, reviewer), await kind.standing(pool, coder(wave, "b"))]).toEqual([ended, ended]);
  expect(await kind.standing(poolName({ kind: "wave", wave: waves.other }), reviewer)).toEqual({ state: "unknown" });

  await world.end(wave, "merged");
  expect([await membersFor(coder(wave, "a")), await kind.seatsOf(reviewer)]).toEqual([[], []]);
  expect(await kind.standing(pool, coder(wave, "a"))).toEqual({ state: "ended", inCharge: null });
});

test("an architect and its plan's supervisor reach each other while it runs", async () => {
  const { world } = await World.chain();
  const store = `${basename(world.repo)}/a`;
  const pool = poolName({ kind: "architect", store });
  const supervisorPost = poolSupervisor(pool);
  let isRunning = true;
  const kind = architectKindWith(async () => isRunning);
  const architect = await launchedThread(world, { kind: "plan", id: store }, "architect", "thread-architect", { [AGENT_VALUE.architectPlan]: store });

  expect(await supervisorIn(pool)).toBe("session-of-a");
  expect((await kind.members(pool, architect)).map(({ address }) => address)).toEqual([supervisorPost, architect]);
  expect(await kind.seatsOf(architect)).toMatchObject([{ pool: { name: pool }, address: architect }]);
  expect(await kind.seatsOf("session-of-a" as SessionId)).toMatchObject([{ pool: { name: pool }, address: supervisorPost }]);
  expect(await kind.seatsOf("session-of-b" as SessionId)).toEqual([]);
  expect(await kind.standing(pool, architect)).toEqual({ state: "member", isReachedInTurnOnly: true });

  isRunning = false;
  expect(await kind.standing(pool, architect)).toEqual({ state: "ended", inCharge: null });
  expect(await kind.standing(pool, supervisorPost)).toEqual({ state: "member" });
  expect(await kind.seatsOf("session-of-a" as SessionId)).toEqual([]);
});

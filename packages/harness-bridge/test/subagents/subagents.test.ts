// Subagents on a real store: the limit per parent, what reaches the parent and when it is woken, and what a new opening
// goes on with.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type HarnessId, type InjectedContext, type ModelId, type SessionId, type TranscriptItem, type TurnId, type TurnResult } from "../../src/contract";
import { openSubagents, RUNNING_LIMIT, type SubagentEngine, type Subagents } from "../../src/subagents";

const PARENT = "parent" as SessionId;
const RUN = {
  agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] },
  harness: "pi" as HarnessId,
  model: "sonnet" as ModelId,
  workspace: "/work",
  isReadOnly: false,
};
const COMPLETED: TurnResult = { status: "completed", usage: null };
const SHORT_RETRY_MS = 5;

/** An engine whose turns end when the test says so. It outlives the host, as the real one. */
class HeldEngine implements SubagentEngine {
  readonly sessions: SessionId[] = [];
  readonly injected: InjectedContext[] = [];
  readonly interrupted: SessionId[] = [];
  readonly readOnlySessions: SessionId[] = [];
  readonly deleted: SessionId[] = [];
  private readonly turns = new Map<string, ReturnType<typeof Promise.withResolvers<TurnResult>>>();
  private readonly reports = new Map<string, string>();
  awaitFailures: EngineError[] = [];
  isParentGone = false;
  /** Every turn start is refused with it. */
  startFailure: EngineError | undefined;
  isDown = false;
  startCount = 0;

  createSession: SubagentEngine["createSession"] = async () => {
    const id = `child-${this.sessions.length + 1}` as SessionId;
    this.sessions.push(id);
    return { id } as Awaited<ReturnType<SubagentEngine["createSession"]>>;
  };
  getSession: SubagentEngine["getSession"] = async (id) => {
    if (this.isDown) throw new EngineError("unavailable", "restarting");
    return { id } as Awaited<ReturnType<SubagentEngine["getSession"]>>;
  };
  sendOnce: SubagentEngine["sendOnce"] = async (session) => {
    this.startCount++;
    if (this.startFailure !== undefined) throw this.startFailure;
    const isRepeat = this.turns.has(session);
    if (!isRepeat) this.turns.set(session, Promise.withResolvers());
    return { turn: session as string as TurnId, isRepeat };
  };
  sentTurn: SubagentEngine["sentTurn"] = async (session) => (this.turns.has(session) ? (session as string as TurnId) : null);
  awaitTurn: SubagentEngine["awaitTurn"] = async (turn) => {
    const failure = this.awaitFailures.shift();
    if (failure !== undefined) throw failure;
    return this.turns.get(turn)!.promise;
  };
  transcript: SubagentEngine["transcript"] = async (session) => {
    const text = this.reports.get(session) ?? "";
    return { items: [{ id: "1", at: "", turn: session as string as TurnId, type: "assistant", text } as TranscriptItem], nextCursor: null };
  };
  moveSession: SubagentEngine["moveSession"] = async (session, _workspace, options) => {
    if (options?.readOnly) this.readOnlySessions.push(session);
    return { id: session } as Awaited<ReturnType<SubagentEngine["moveSession"]>>;
  };
  interrupt: SubagentEngine["interrupt"] = async (session) => {
    this.interrupted.push(session);
    this.turns.get(session)?.resolve({ status: "interrupted" });
  };
  deleteSession: SubagentEngine["deleteSession"] = async (session) => {
    if (this.isDown) throw new EngineError("unavailable", "restarting");
    this.deleted.push(session);
  };
  injectContext: SubagentEngine["injectContext"] = async (_session, context) => {
    if (this.isParentGone) throw new EngineError("not_found", "gone");
    this.injected.push(context);
    return { into: "idle" };
  };

  async endTurn(child: number, result: TurnResult = COMPLETED, report = `report ${child}`): Promise<void> {
    const session = `child-${child}`;
    await until(() => this.turns.has(session));
    this.reports.set(session, report);
    this.turns.get(session)!.resolve(result);
  }
}

let directory: string;
let engine: HeldEngine;
let subagents: Subagents;

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "subagents-"));
  engine = new HeldEngine();
  subagents = await open();
});
afterEach(async () => {
  await subagents.close();
  await rm(directory, { recursive: true });
});

const open = () =>
  openSubagents({
    engine,
    statePath: join(directory, "subagents.sqlite"),
    reportsDirectory: join(directory, "reports"),
    hostName: "test",
    retryIntervalMs: SHORT_RETRY_MS,
  });
const start = (title: string) => subagents.start({ parent: PARENT, title, task: "look", run: RUN });
const states = () => subagents.list(PARENT).map(({ state }) => state);

async function until(isDone: () => boolean): Promise<void> {
  while (!isDone()) await Bun.sleep(1);
}

test("only the last report of several subagents wakes the parent", async () => {
  start("one");
  start("two");
  await engine.endTurn(2);
  await until(() => engine.injected.length === 1);
  await engine.endTurn(1);
  await until(() => engine.injected.length === 2);

  expect(engine.injected.map(({ react }) => react)).toEqual([false, true]);
  expect(engine.injected[1]!.text).toContain("report 1");
});

test("a failed last subagent wakes the parent and says why", async () => {
  start("one");
  await engine.endTurn(1, { status: "failed", reason: "error", message: "no credit" });
  await until(() => engine.injected.length === 1);

  expect(engine.injected[0]).toMatchObject({ react: true, outcome: "error" });
  expect(engine.injected[0]!.text).toContain("no credit");
});

test("a subagent above the limit starts when another one ends", async () => {
  for (let count = 0; count <= RUNNING_LIMIT; count++) start(`${count}`);
  await until(() => engine.sessions.length === RUNNING_LIMIT);
  expect(states().at(-1)).toBe("queued");

  await engine.endTurn(1);
  await until(() => engine.sessions.length === RUNNING_LIMIT + 1);
  expect(states()).toEqual(["completed", "running", "running", "running", "running"]);
});

test("a new opening goes on with a running subagent in its session", async () => {
  start("one");
  await until(() => subagents.list(PARENT)[0]!.session !== undefined);
  await subagents.close();
  subagents = await open();
  await engine.endTurn(1);
  await until(() => engine.injected.length === 1);

  expect(engine.sessions).toHaveLength(1);
  expect(engine.injected[0]!.react).toBe(true);
});

test("an engine that cannot be reached for a while fails no subagent", async () => {
  engine.awaitFailures = [new EngineError("unavailable", "restarting")];
  start("one");
  await engine.endTurn(1);
  await until(() => engine.injected.length === 1);

  expect(states()).toEqual(["completed"]);
});

test("a subagent whose turn can never start fails and wakes the parent", async () => {
  engine.startFailure = new EngineError("unavailable", "Pi refused prompt: No API key found");
  start("one");
  await until(() => engine.injected.length === 1);

  expect(states()).toEqual(["failed"]);
  expect(engine.injected[0]).toMatchObject({ react: true, outcome: "error" });
  expect(engine.injected[0]!.text).toContain("No API key found");
});

test("a start is repeated without limit while the engine is down", async () => {
  engine.startFailure = new EngineError("unavailable", "restarting");
  engine.isDown = true;
  start("one");
  await until(() => engine.startCount > 6);
  engine.startFailure = undefined;
  await engine.endTurn(1);
  await until(() => engine.injected.length === 1);

  expect(states()).toEqual(["completed"]);
});

test("a parent is busy until its cancelled subagent's turn ended", async () => {
  const { id } = start("one");
  await until(() => engine.startCount === 1);
  await Bun.sleep(1);
  engine.interrupt = async () => undefined;
  await subagents.cancelAll(PARENT);
  expect(subagents.find(id)!.state).toBe("cancelled");
  expect(subagents.busyParents()).toEqual([PARENT]);

  await engine.endTurn(1, { status: "interrupted" });
  await until(() => subagents.busyParents().length === 0);
});

test.each(["the same host", "a new opening"])("%s stops a cancelled subagent whose interrupt did not get through", async (host) => {
  start("one");
  await until(() => engine.startCount === 1);
  await Bun.sleep(1);
  const { interrupt } = engine;
  let failedCount = 0;
  engine.interrupt = async () => {
    failedCount++;
    throw new EngineError("unavailable", "restarting");
  };
  await subagents.cancelAll(PARENT);
  await until(() => failedCount > 0);
  expect(subagents.busyParents()).toEqual([PARENT]);

  if (host === "a new opening") {
    await subagents.close();
    subagents = await open();
    expect(subagents.busyParents()).toEqual([PARENT]);
  }
  engine.interrupt = interrupt;
  await until(() => subagents.busyParents().length === 0);
  expect(engine.interrupted).toEqual(["child-1" as SessionId]);
});

test("a report a call waited for is not given to the parent again", async () => {
  const { id } = start("one");
  const report = subagents.waitForReport(id, new AbortController().signal);
  await engine.endTurn(1);

  expect(await report).toContain("report 1");
  await Bun.sleep(SHORT_RETRY_MS * 4);
  expect(engine.injected).toEqual([]);
});

test("a call that stopped waiting leaves the report to the parent", async () => {
  const { id } = start("one");
  const caller = new AbortController();
  const report = subagents.waitForReport(id, caller.signal);
  caller.abort();
  expect(await report).toBeUndefined();

  await engine.endTurn(1);
  await until(() => engine.injected.length === 1);
  expect(engine.injected[0]!.react).toBe(true);
});

test("cancelling all of a parent interrupts the running ones and starts and tells nothing", async () => {
  for (let count = 0; count <= RUNNING_LIMIT; count++) start(`${count}`);
  await until(() => subagents.list(PARENT).filter(({ session }) => session !== undefined).length === RUNNING_LIMIT);
  await subagents.cancelAll(PARENT);
  await Bun.sleep(SHORT_RETRY_MS * 4);

  expect(new Set(states())).toEqual(new Set(["cancelled"]));
  expect(engine.interrupted).toHaveLength(RUNNING_LIMIT);
  expect(engine.sessions).toHaveLength(RUNNING_LIMIT);
  expect(engine.injected).toEqual([]);
});

test("the subagents of a parent found deleted are stopped and removed", async () => {
  engine.isParentGone = true;
  start("one");
  start("two");
  await engine.endTurn(1);
  await until(() => states().length === 0);

  expect(engine.interrupted).toEqual(["child-2" as SessionId]);
});

test.each(["the same host", "a new opening"])("%s leaves no row, report or session of a deleted parent", async (host) => {
  start("ended");
  await engine.endTurn(1);
  await until(() => engine.injected.length === 1);
  start("running");
  await until(() => engine.startCount === 2);
  await Bun.sleep(1);

  engine.isDown = true;
  await subagents.forgetAll(PARENT);
  if (host === "a new opening") {
    await subagents.close();
    subagents = await open();
  }
  await Bun.sleep(SHORT_RETRY_MS * 2);
  expect(states()).toHaveLength(2);

  engine.isDown = false;
  await until(() => states().length === 0);
  expect([...engine.deleted].sort()).toEqual(["child-1", "child-2"] as SessionId[]);
  expect(await readdir(join(directory, "reports"))).toEqual([]);
});

test("a subagent cancelled while its session is created leaves no session", async () => {
  const { createSession } = engine;
  const mayCreate = Promise.withResolvers<void>();
  engine.createSession = async (input) => {
    await mayCreate.promise;
    return createSession(input);
  };
  start("one");
  await subagents.cancelAll(PARENT);
  mayCreate.resolve();
  await until(() => engine.deleted.length === 1);

  expect(engine.deleted).toEqual(engine.sessions);
});

test("a long report is cut for the parent and kept whole in its file", async () => {
  const report = "a finding\n".repeat(2_000);
  start("one");
  await engine.endTurn(1, COMPLETED, report);
  await until(() => engine.injected.length === 1);

  const { reportPath } = subagents.list(PARENT)[0]!;
  expect(engine.injected[0]!.text.length).toBeLessThan(report.length / 2);
  expect(engine.injected[0]!.text).toContain(reportPath!);
  expect(await readFile(reportPath!, "utf8")).toBe(report);
});

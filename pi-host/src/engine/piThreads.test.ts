/**
 * The Pi-mode engine (contract engine-choice, "Ids on pi") over two in-memory fake engines in place of `connectPi` and
 * the t3 connection: thread ids, read-only t3 threads, listing, the stored mapping and that t3 is never written.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  EngineError,
  type Cursor,
  type Engine,
  type EngineEvent,
  type Harness,
  type HarnessId,
  type ImageId,
  type SessionId,
  type SessionSummary,
  type TurnId,
} from "harness-bridge";
import { PI_THREADS_FILE, PiThreadsEngine, type T3Reads } from "./piThreads.ts";

type Call = { method: string; args: unknown[] };

/** An engine holding `sessions` in memory; it records every call and rejects them all `unavailable` while `isDown`. */
class FakeEngine {
  readonly calls: Call[] = [];
  isDown = false;
  readonly events: EngineEvent[] = [];
  readonly openDialogs = new Set<string>();
  private readonly issuedTurns = new Set<string>();

  constructor(
    readonly name: string,
    readonly sessions: SessionSummary[],
    private readonly harnessIds: string[],
  ) {}

  readonly engine = new Proxy({} as Engine, {
    get: (_target, method) => {
      if (method === "capabilities") return new Set(["archive", "pin"]);
      if (method === "then" || typeof method !== "string") return undefined;
      const operation = (this as unknown as Record<string, (...args: unknown[]) => unknown>)[`op_${method}`];
      return (...args: unknown[]) => {
        this.calls.push({ method, args });
        if (method === "events") return this.op_events(...(args as [{ session?: string }]));
        if (this.isDown) return Promise.reject(new EngineError("unavailable", `${this.name} is down`));
        return Promise.resolve(operation ? operation.apply(this, args) : undefined);
      };
    },
  });

  session(id: string): SessionSummary {
    const session = this.sessions.find((candidate) => candidate.id === id);
    if (session === undefined) throw new EngineError("not_found", `${this.name} has no session ${id}`);
    return session;
  }

  op_harnesses(): Harness[] {
    return this.harnessIds.map((id) => ({ id: id as HarnessId, label: `${id} label`, capabilities: new Set(["archive"]), models: [] }));
  }

  /** Pages of `limit` (all without), the cursor the offset. */
  op_list(opts: { cursor?: string; limit?: number; archived?: boolean } = {}) {
    const listed = this.sessions.filter((session) => opts.archived === undefined || session.archived === opts.archived);
    const start = Number(opts.cursor ?? 0);
    const end = opts.limit === undefined ? listed.length : start + opts.limit;
    return { items: listed.slice(start, end), nextCursor: end < listed.length ? String(end) : null };
  }

  op_getSession(id: string) {
    return this.session(id);
  }

  op_search(query: string) {
    return this.sessions.filter((session) => session.title.includes(query)).map((session) => ({ session: session.id, snippet: query }));
  }

  op_transcript(id: string) {
    this.session(id);
    return { items: [{ id: "item-1", turn: `turn of ${id}`, at: AT, type: "assistant", text: `${this.name} history of ${id}` }], nextCursor: null };
  }

  op_archive(id: string, archived: boolean) {
    Object.assign(this.session(id), { archived });
  }

  op_pin(id: string, pinned: boolean) {
    Object.assign(this.session(id), { pinned });
  }

  op_send(id: string) {
    this.session(id);
    const turn = `${this.name} turn of ${id}`;
    this.issuedTurns.add(turn);
    return turn;
  }

  op_awaitTurn(turn: string) {
    if (!this.issuedTurns.has(turn)) throw new EngineError("not_found", `${this.name} issued no turn ${turn}`);
    return { status: "completed", usage: null, issuedBy: this.name };
  }

  op_image(id: string) {
    if (!id.startsWith(this.name)) throw new EngineError("not_found", `${this.name} has no image ${id}`);
    return new TextEncoder().encode(this.name);
  }

  op_answerDialog(requestId: string) {
    if (!this.openDialogs.has(requestId)) throw new EngineError("not_found", `${this.name} has no dialog ${requestId}`);
    this.openDialogs.delete(requestId);
  }

  op_answerSecret(requestId: string) {
    throw new EngineError("not_found", `${this.name} has no secret request ${requestId}`);
  }

  op_setModel(id: string) {
    return this.session(id);
  }

  op_events(scope: { session?: string }): AsyncIterable<EngineEvent> {
    const events = this.events.filter((event) => scope.session === undefined || event.session === scope.session);
    return (async function* () {
      yield* events;
    })();
  }
}

const AT = "2026-01-01T00:00:00.000Z";

function summary(id: string, fields: Partial<SessionSummary> = {}): SessionSummary {
  return {
    id: id as SessionId,
    harness: "pi-bare" as HarnessId,
    model: "provider/model" as SessionSummary["model"],
    thinking: null,
    workspace: "/work",
    title: "",
    createdAt: AT,
    updatedAt: AT,
    status: "idle",
    archived: false,
    pinned: false,
    ...fields,
  };
}

/** t3 methods `PiThreadsEngine` may call: reads only. */
const T3_READS = new Set([
  "harnesses", "list", "getSession", "search", "transcript", "checkpoints", "contextUsage", "contextBreakdown",
  "pendingMessages", "pendingDialogs", "image", "events", "awaitTurn", "close",
]);

const folders: string[] = [];
const t3Fakes: FakeEngine[] = [];

afterEach(() => {
  for (const t3 of t3Fakes.splice(0)) {
    const writes = t3.calls.map((call) => call.method).filter((method) => !T3_READS.has(method));
    expect(writes).toEqual([]);
  }
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

function mappingPath(): string {
  const folder = mkdtempSync(join(tmpdir(), "pi-threads-"));
  folders.push(folder);
  return join(folder, PI_THREADS_FILE);
}

/**
 * The world of most tests:
 * - t3 `t3-planning` (pi-bare, title Planning, pinned) whose Pi session is `pi-planning`
 * - t3 `pi-imported`, an import copy (ids equal)
 * - t3 `t3-claude` of claude-bare, which Pi does not serve
 * - t3 `t3-unstarted` of pi-bare that never started its harness process (no `harnessSessionId`)
 * - Pi's own terminal session `pi-terminal`
 */
function world(path = mappingPath()) {
  const t3 = new FakeEngine("t3", [
    summary("t3-planning", { title: "Planning", pinned: true, harnessSessionId: "pi-planning", updatedAt: "2026-01-04T00:00:00.000Z" }),
    summary("pi-imported", { title: "Imported", harnessSessionId: "pi-imported", updatedAt: "2026-01-03T00:00:00.000Z" }),
    summary("t3-claude", { title: "Claude work", harness: "claude-bare" as HarnessId, harnessSessionId: "claude-1", updatedAt: "2026-01-02T00:00:00.000Z" }),
    summary("t3-unstarted", { title: "Unstarted", updatedAt: "2026-01-01T00:00:00.000Z" }),
  ], ["pi-bare", "claude-bare"]);
  const pi = new FakeEngine("pi", [
    summary("pi-planning", { title: "first prompt", harnessSessionId: "pi-planning", updatedAt: "2026-02-04T00:00:00.000Z" }),
    summary("pi-imported", { title: "Imported in Pi", harnessSessionId: "pi-imported", updatedAt: "2026-02-03T00:00:00.000Z" }),
    summary("pi-terminal", { title: "Terminal", harnessSessionId: "pi-terminal", updatedAt: "2026-02-02T00:00:00.000Z" }),
  ], ["pi-bare"]);
  t3Fakes.push(t3);
  return { t3, pi, path, engine: composed(pi, t3, path) };
}

function composed(pi: FakeEngine, t3: FakeEngine, path: string): PiThreadsEngine {
  return new PiThreadsEngine({ pi: pi.engine, connectT3: async () => t3.engine as T3Reads, mappingPath: path });
}

async function collected(events: AsyncIterable<EngineEvent>): Promise<EngineEvent[]> {
  const all: EngineEvent[] = [];
  for await (const event of events) all.push(event);
  return all;
}

async function rejection(promise: Promise<unknown>): Promise<EngineError> {
  const error = await promise.then(() => undefined, (failure: unknown) => failure);
  if (!(error instanceof EngineError)) throw new Error(`expected an EngineError, got ${String(error)}`);
  return error;
}

const id = (value: string) => value as SessionId;

test("a t3 thread with a Pi session is read and written through Pi under the t3 id, with t3's title and marks", async () => {
  const { engine, pi } = world();

  const thread = await engine.getSession(id("t3-planning"));
  await engine.send(id("t3-planning"), { message: [{ type: "text", text: "go on" }] });
  const transcript = await engine.transcript(id("t3-planning"));
  const imported = await engine.getSession(id("pi-imported"));

  expect(thread).toMatchObject({ id: "t3-planning", title: "Planning", pinned: true, archived: false, harnessSessionId: "pi-planning" });
  expect(pi.session("pi-planning").pinned).toBe(true);
  expect(pi.calls.find((call) => call.method === "send")?.args[0]).toBe("pi-planning");
  expect(transcript.items[0]).toMatchObject({ text: "pi history of pi-planning" });
  expect(imported).toMatchObject({ id: "pi-imported", title: "Imported", harnessSessionId: "pi-imported" });
});

test("events and ids without a session go to the engine that issued them, sessions under thread ids", async () => {
  const { engine, pi, t3 } = world();
  const dialog = { requestId: "pi dialog", session: id("pi-planning"), title: "Ask", message: null, timeoutMs: null, kind: "confirm" as const };
  pi.events.push(
    { cursor: "c1" as Cursor, session: id("pi-planning"), at: AT, type: "session.updated", summary: pi.session("pi-planning") },
    { cursor: "c2" as Cursor, session: id("pi-planning"), at: AT, type: "dialog.requested", request: dialog },
  );
  t3.events.push({ cursor: "t1" as Cursor, session: id("t3-claude"), at: AT, type: "turn.started", turn: "t3 run" as TurnId });
  pi.openDialogs.add("pi dialog");
  const t3Turn = await t3.engine.send(id("t3-claude"), { message: [] });
  t3.calls.length = 0;

  const threadEvents = await collected(engine.events({ session: id("t3-planning") }));
  const allEvents = await collected(engine.events({ all: true }));
  const t3Events = await collected(engine.events({ session: id("t3-claude") }));
  const piTurn = await engine.send(id("pi-terminal"), { message: [] });

  expect(threadEvents.map((event) => String(event.session))).toEqual(["t3-planning", "t3-planning"]);
  expect(threadEvents[0]).toMatchObject({ summary: { id: "t3-planning", title: "Planning" } });
  expect(threadEvents[1]).toMatchObject({ request: { requestId: "pi dialog", session: "t3-planning" } });
  expect(allEvents.map((event) => String(event.session))).toEqual(["t3-planning", "t3-planning"]);
  expect(t3Events).toMatchObject([{ session: "t3-claude", cursor: "t1" }]);
  expect(await engine.awaitTurn(piTurn)).toMatchObject({ issuedBy: "pi" });
  expect(await engine.awaitTurn(t3Turn)).toMatchObject({ issuedBy: "t3" });
  expect(new TextDecoder().decode(await engine.image("pi image" as ImageId))).toBe("pi");
  expect(new TextDecoder().decode(await engine.image("t3 image" as ImageId))).toBe("t3");
  await engine.answerDialog("pi dialog", { confirmed: true });
  expect(pi.openDialogs.size).toBe(0);
  const t3Dialog = await rejection(engine.answerDialog(JSON.stringify(["t3-claude", "request"]), { confirmed: true }));
  expect(t3Dialog.code).toBe("unsupported");
});

test("a t3 thread Pi does not serve is listed and readable, and each changing call rejects in plain words", async () => {
  const { engine } = world();
  const changes: [string, (thread: SessionId) => Promise<unknown>][] = [
    ["send", (thread) => engine.send(thread, { message: [] })],
    ["interrupt", (thread) => engine.interrupt(thread)],
    ["runCommand", (thread) => engine.runCommand(thread, { name: "compact" })],
    ["setModel", (thread) => engine.setModel(thread, { thinking: "high" })],
    ["setAgent", (thread) => engine.setAgent(thread, { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] })],
    ["injectContext", (thread) => engine.injectContext(thread, { text: "t", summary: "s", outcome: "info", source: { kind: "consumer", name: "n" }, react: true })],
    ["rewind", (thread) => engine.rewind(thread, "checkpoint" as never, { restoreFiles: false })],
    ["removeTurn", (thread) => engine.removeTurn(thread, "turn" as TurnId)],
    ["fork", (thread) => engine.fork(thread)],
    ["archive", (thread) => engine.archive(thread, true)],
    ["pin", (thread) => engine.pin(thread, true)],
    ["deleteSession", (thread) => engine.deleteSession(thread)],
    ["answerSecret", () => engine.answerSecret(JSON.stringify(["t3-claude", "request"]), { declined: true })],
  ];

  const thread = await engine.getSession(id("t3-claude"));
  const transcript = await engine.transcript(id("t3-claude"));
  const harnesses = await engine.harnesses();
  const unstarted = await engine.getSession(id("t3-unstarted"));
  const unstartedSend = await rejection(engine.send(id("t3-unstarted"), { message: [] }));
  const created = await rejection(engine.createSession({ agent: {} as never, harness: "claude-bare" as HarnessId, model: "m" as never, workspace: "/work" }));

  expect(thread).toMatchObject({ id: "t3-claude", title: "Claude work" });
  expect(transcript.items[0]).toMatchObject({ text: "t3 history of t3-claude" });
  expect(unstarted).toMatchObject({ id: "t3-unstarted", harness: "pi-bare" });
  expect(unstartedSend.code).toBe("unsupported");
  expect(harnesses.find((harness) => harness.id === "claude-bare")).toEqual({ id: "claude-bare" as HarnessId, label: "claude-bare label", capabilities: new Set(), models: [] });
  expect(created.code).toBe("unsupported");
  for (const [method, change] of changes) {
    const error = await rejection(change(id("t3-claude")));
    expect({ method, code: error.code, namesHarness: error.message.includes("claude-bare") }).toEqual({ method, code: "unsupported", namesHarness: true });
  }
});

test("list and search answer each thread once across pages", async () => {
  const { engine } = world();
  const listed: string[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ limit: 2, cursor });
    listed.push(...page.items.map((thread) => String(thread.id)));
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);

  const matches = await engine.search("Imported");

  expect(listed).toEqual(["t3-planning", "pi-imported", "pi-terminal", "t3-claude", "t3-unstarted"]);
  expect(matches.map((match) => String(match.session))).toEqual(["pi-imported"]);
});

test("with t3 down the stored mapping keeps the ids; never mapped, calls reject unavailable", async () => {
  const { pi, t3, path, engine } = world();
  await engine.list();
  await engine.close();
  t3.isDown = true;
  const unmappedPi = new FakeEngine("pi", [summary("pi-planning", { harnessSessionId: "pi-planning" })], ["pi-bare"]);

  const restarted = composed(pi, t3, path);
  const thread = await restarted.getSession(id("t3-planning"));
  const listed = (await restarted.list()).items.map((item) => String(item.id));
  const neverMapped = await rejection(composed(unmappedPi, t3, mappingPath()).getSession(id("pi-planning")));

  expect(thread).toMatchObject({ id: "t3-planning", title: "Planning" });
  expect(listed).toEqual(["t3-planning", "pi-imported", "pi-terminal", "t3-claude", "t3-unstarted"]);
  expect(neverMapped.code).toBe("unavailable");
});

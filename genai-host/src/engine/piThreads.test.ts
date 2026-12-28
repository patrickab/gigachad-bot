/** The engine genai-host serves, over an in-memory fake Pi engine and a threads store in a temp directory. */
import { afterEach, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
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
  type TranscriptItem,
  type TurnId,
  type TurnUsage,
} from "harness-bridge";
import { writeAtomically } from "../json.ts";
import { PiThreadsEngine } from "./piThreads.ts";
import { openThreadsStore, type ThreadsStore } from "./threadsStore.ts";

type Call = { method: string; args: unknown[] };

/** A Pi engine holding `sessions` in memory; it records every call. */
class FakePi {
  readonly calls: Call[] = [];
  readonly events: EngineEvent[] = [];

  constructor(readonly sessions: SessionSummary[]) {}

  readonly engine = new Proxy({} as Engine, {
    get: (_target, method) => {
      if (method === "capabilities") return new Set(["archive", "pin"]);
      if (method === "then" || typeof method !== "string") return undefined;
      const operation = (this as unknown as Record<string, (...args: unknown[]) => unknown>)[`op_${method}`];
      return (...args: unknown[]) => {
        this.calls.push({ method, args });
        if (method === "events") return this.op_events(...(args as [{ session?: string }]));
        try {
          return Promise.resolve(operation ? operation.apply(this, args) : undefined);
        } catch (error) {
          return Promise.reject(error);
        }
      };
    },
  });

  session(id: string): SessionSummary {
    const session = this.sessions.find((candidate) => candidate.id === id);
    if (session === undefined) throw new EngineError("not_found", `Pi has no session ${id}`);
    return session;
  }

  op_harnesses(): Harness[] {
    return [{ id: "pi-bare" as HarnessId, label: "Pi", capabilities: new Set(["archive"]), models: [] }];
  }

  /** Pages of `limit` (all without), the cursor the offset. */
  op_list(opts: { cursor?: string; limit?: number } = {}) {
    const start = Number(opts.cursor ?? 0);
    const end = opts.limit === undefined ? this.sessions.length : start + opts.limit;
    return { items: this.sessions.slice(start, end), nextCursor: end < this.sessions.length ? String(end) : null };
  }

  op_getSession(id: string) {
    return this.session(id);
  }

  op_search(query: string, opts: { sessions?: string[] } = {}) {
    const isWanted = (session: SessionSummary) => opts.sessions?.includes(session.id) ?? true;
    return this.sessions.filter((session) => isWanted(session) && session.title.includes(query)).map((session) => ({ session: session.id, snippet: query }));
  }

  op_rename(id: string, title: string) {
    if (title.trim() === "") throw new EngineError("invalid_input", "blank");
    this.session(id).title = title;
  }

  op_transcript(id: string) {
    this.session(id);
    return { items: [{ id: "item-1", turn: `turn of ${id}`, at: AT, type: "assistant", text: `Pi history of ${id}` }], nextCursor: null };
  }

  op_send(id: string) {
    this.session(id);
    return `turn of ${id}`;
  }

  op_sessionUsage(id: string) {
    this.session(id);
    return PI_USAGE;
  }

  op_image(id: string) {
    throw new EngineError("not_found", `Pi has no image ${id}`);
  }

  op_events(scope: { session?: string }): AsyncIterable<EngineEvent> {
    const events = this.events.filter((event) => scope.session === undefined || event.session === scope.session);
    return (async function* () {
      yield* events;
    })();
  }
}

const PI_USAGE: TurnUsage = { inputTokens: 1, outputTokens: 2, cacheReadTokens: 3, cacheWriteTokens: 4, costUsd: 0.5 };
const AT = "2026-01-01T00:00:00.000Z";

function summary(id: string, fields: Partial<SessionSummary> = {}): SessionSummary {
  return {
    id: id as SessionId,
    harness: "pi-bare" as HarnessId,
    model: "provider/model" as SessionSummary["model"],
    thinking: null,
    workspace: "/work",
    isReadOnly: false,
    title: "",
    createdAt: AT,
    updatedAt: AT,
    status: "idle",
    archived: false,
    pinned: false,
    visibility: "listed",
    ...fields,
  };
}

const directories: string[] = [];

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function storeDirectory(): string {
  const directory = mkdtempSync(join(tmpdir(), "pi-threads-"));
  directories.push(directory);
  return directory;
}

const id = (value: string) => value as SessionId;
const CLAUDE_IMAGE = "claude image" as ImageId;
const CLAUDE_TRANSCRIPT: TranscriptItem[] = [
  { id: "item-1", turn: "turn-1" as TurnId, at: AT, type: "user", content: [{ type: "text", text: "Look at this" }] },
  { id: "item-2", turn: "turn-1" as TurnId, at: AT, type: "assistant", text: "Claude's answer" },
];

const hashed = (name: string) => createHash("sha256").update(name).digest("hex");

function writeJson(path: string, content: object): Promise<void> {
  return writeAtomically(path, JSON.stringify({ version: 1, ...content }));
}

/**
 * Moved threads `old-planning` (served by `pi-planning`) and `old-gone` (its Pi session deleted), frozen threads
 * `claude-work` (claude-bare) and `pi-unstarted` (pi-bare, never got a Pi session), Pi's own `pi-terminal`.
 */
async function populatedStore(directory = storeDirectory()): Promise<ThreadsStore> {
  await writeJson(join(directory, "moved-threads.json"), {
    moved: {
      "old-planning": { piSession: "pi-planning", title: "Planning" },
      "old-gone": { piSession: "pi-deleted", title: "Gone" },
    },
  });
  const claudeWork = summary("claude-work", {
    title: "Claude work",
    harness: "claude-bare" as HarnessId,
    status: "running",
    updatedAt: "2026-01-02T00:00:00.000Z",
  });
  const piUnstarted = summary("pi-unstarted", { title: "Unstarted", updatedAt: "2026-01-01T00:00:00.000Z" });
  // As an index written before `visibility` existed.
  const threads = [claudeWork, piUnstarted].map(({ visibility: _, ...stored }) => stored as SessionSummary);
  const frozen = join(directory, "frozen-threads");
  await writeJson(join(frozen, "index.json"), { harnesses: [{ id: "claude-bare", label: "Claude" }], threads });
  await writeJson(join(frozen, "transcripts", `${hashed("claude-work")}.json`), { transcript: CLAUDE_TRANSCRIPT });
  await writeAtomically(join(frozen, "images", hashed(CLAUDE_IMAGE)), new Uint8Array([7, 8]));
  return openThreadsStore(directory);
}

function fakePi(): FakePi {
  return new FakePi([
    summary("pi-planning", { title: "first prompt", harnessSessionId: "pi-planning", updatedAt: "2026-02-04T00:00:00.000Z" }),
    summary("pi-terminal", { title: "Terminal", harnessSessionId: "pi-terminal", updatedAt: "2026-02-02T00:00:00.000Z" }),
  ]);
}

async function collected(events: AsyncIterable<EngineEvent>): Promise<EngineEvent[]> {
  const all: EngineEvent[] = [];
  for await (const event of events) all.push(event);
  return all;
}

async function rejectionCode(promise: Promise<unknown>): Promise<string> {
  const error = await promise.then(() => undefined, (failure: unknown) => failure);
  if (!(error instanceof EngineError)) throw new Error(`expected an EngineError, got ${String(error)}`);
  return error.code;
}

async function allListed(engine: Engine, limit: number): Promise<string[]> {
  const listed: string[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ limit, cursor });
    listed.push(...page.items.map((thread) => String(thread.id)));
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);
  return listed;
}

test("a moved thread is served by its Pi session under its old id with the stored title, listed once", async () => {
  const pi = fakePi();
  pi.events.push({ cursor: "c1" as Cursor, session: id("pi-planning"), at: AT, type: "session.updated", summary: pi.session("pi-planning") });
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore() });

  const thread = await engine.getSession(id("old-planning"));
  await engine.send(id("old-planning"), { message: [{ type: "text", text: "go on" }] });
  await engine.sendOnce(id("old-planning"), { message: [{ type: "text", text: "go on" }], key: "message-1" });
  await engine.sentTurn(id("old-planning"), "message-1");
  const transcript = await engine.transcript(id("old-planning"));
  const threadEvents = await collected(engine.events({ session: id("old-planning") }));
  const allEvents = await collected(engine.events({ all: true }));
  const listed = await allListed(engine, 1);

  expect(thread).toMatchObject({ id: "old-planning", title: "Planning", harnessSessionId: "pi-planning" });
  expect(pi.calls.find((call) => call.method === "send")?.args[0]).toBe("pi-planning");
  expect(pi.calls.find((call) => call.method === "sendOnce")?.args[0]).toBe("pi-planning");
  expect(pi.calls.find((call) => call.method === "sentTurn")?.args).toEqual(["pi-planning", "message-1"]);
  expect(transcript.items[0]).toMatchObject({ text: "Pi history of pi-planning" });
  expect(threadEvents).toMatchObject([{ session: "old-planning", summary: { id: "old-planning", title: "Planning" } }]);
  expect(allEvents).toMatchObject([{ session: "old-planning" }]);
  expect(listed).toEqual(["old-planning", "pi-terminal", "claude-work", "pi-unstarted"]);
});

test("a frozen thread is listed, found by title and read from the store, and refuses every change", async () => {
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: await populatedStore() });
  const claudeWork = id("claude-work");

  const thread = await engine.getSession(claudeWork);
  const matches = await engine.search("claude");
  const firstPage = await engine.transcript(claudeWork, { limit: 1 });
  const secondPage = await engine.transcript(claudeWork, { cursor: firstPage.nextCursor!, limit: 1 });
  const image = await engine.image(CLAUDE_IMAGE);
  const unknownImageCode = await rejectionCode(engine.image("no such image" as ImageId));
  const events = engine.events({ session: claudeWork })[Symbol.asyncIterator]();
  const firstEvent = events.next();
  const whileOpen = await Promise.race([firstEvent, Bun.sleep(50).then(() => "silent")]);
  await events.return?.();
  const liveState = {
    checkpoints: await engine.checkpoints(claudeWork),
    pendingMessages: await engine.pendingMessages(claudeWork),
    pendingDialogs: await engine.pendingDialogs(claudeWork),
    sentTurn: await engine.sentTurn(claudeWork, "message-1"),
    whileOpen,
    afterReturn: await firstEvent,
  };
  const changeCodes = {
    send: await rejectionCode(engine.send(claudeWork, { message: [{ type: "text", text: "go on" }] })),
    setModel: await rejectionCode(engine.setModel(claudeWork, { thinking: "high" })),
    archive: await rejectionCode(engine.archive(claudeWork, true)),
    sendToFrozenPiThread: await rejectionCode(engine.send(id("pi-unstarted"), { message: [{ type: "text", text: "go on" }] })),
  };
  const harnesses = await engine.harnesses();
  const harness = harnesses.find((candidate) => candidate.id === "claude-bare");
  const piHarness = harnesses.find((candidate) => candidate.id === "pi-bare");

  expect(thread).toMatchObject({ id: "claude-work", title: "Claude work", status: "idle" });
  expect(matches.map((match) => String(match.session))).toEqual(["claude-work"]);
  expect([...firstPage.items, ...secondPage.items]).toEqual(CLAUDE_TRANSCRIPT);
  expect(secondPage.nextCursor).toBeNull();
  expect([...image]).toEqual([7, 8]);
  expect(unknownImageCode).toBe("not_found");
  expect(liveState).toEqual({ checkpoints: [], pendingMessages: [], pendingDialogs: [], sentTurn: null, whileOpen: "silent", afterReturn: { value: undefined, done: true } });
  expect(changeCodes).toEqual({ send: "unsupported", setModel: "unsupported", archive: "unsupported", sendToFrozenPiThread: "unsupported" });
  expect(piHarness?.capabilities).toEqual(new Set(["archive"]));
  expect(harness).toEqual({ id: "claude-bare" as HarnessId, label: "Claude", capabilities: new Set(), models: [] });
});

test("the wanted thread ids restrict the search for Pi, moved and frozen threads", async () => {
  const pi = fakePi();
  for (const session of pi.sessions) session.title = "Unstarted work";
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore() });
  const threadsFound = async (sessions?: string[]) => {
    const matches = await engine.search("Unstarted", sessions && { sessions: sessions.map(id) });
    return matches.map((match) => String(match.session));
  };

  expect(await threadsFound()).toEqual(["old-planning", "pi-terminal", "pi-unstarted"]);
  for (const thread of ["old-planning", "pi-terminal", "pi-unstarted"]) expect(await threadsFound([thread])).toEqual([thread]);
  expect(await threadsFound(["claude-work"])).toEqual([]);
  expect(await threadsFound([])).toEqual([]);
});

test("sessionUsage asks a moved thread's Pi session, and a frozen thread rejects unsupported", async () => {
  const pi = fakePi();
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore() });

  const usage = await engine.sessionUsage(id("old-planning"));
  const frozenCode = await rejectionCode(engine.sessionUsage(id("claude-work")));

  expect(usage).toEqual(PI_USAGE);
  expect(pi.calls).toEqual([{ method: "sessionUsage", args: ["pi-planning"] }]);
  expect(frozenCode).toBe("unsupported");
});

test("without a limit every thread comes in one page, newest first, from one listing of Pi", async () => {
  const minuteOfFebruary = (minute: number) => new Date(Date.UTC(2026, 1, 1, 0, minute)).toISOString();
  const nativeSessions = Array.from({ length: 60 }, (_, minute) => summary(`native-${minute}`, { updatedAt: minuteOfFebruary(minute) }));
  const movedSession = summary("pi-planning", { updatedAt: minuteOfFebruary(30) });
  const pi = new FakePi([...nativeSessions, movedSession]);
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore() });

  const page = await engine.list();

  const nativeNewestFirst = nativeSessions.map((session) => String(session.id)).reverse();
  const newerThanMoved = nativeNewestFirst.slice(0, 29);
  const sameAgeOrOlder = nativeNewestFirst.slice(29);
  expect(page.items.map((thread) => String(thread.id))).toEqual([...newerThanMoved, "old-planning", ...sameAgeOrOlder, "claude-work", "pi-unstarted"]);
  expect(page.nextCursor).toBeNull();
  expect(pi.calls.filter((call) => call.method === "list")).toHaveLength(1);
});

test("visibility reaches Pi under the Pi session's id, and a frozen thread is listed as visible only", async () => {
  const pi = fakePi();
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore() });

  await engine.setVisibility(id("old-planning"), "hidden");
  await engine.fork(id("old-planning"), undefined, { visibility: "hidden" }).catch(() => undefined);
  const hidden = await engine.list({ visibility: "hidden" });
  const listed = await engine.list({ visibility: "listed" });

  expect(pi.calls).toContainEqual({ method: "setVisibility", args: ["pi-planning", "hidden"] });
  expect(pi.calls).toContainEqual({ method: "fork", args: ["pi-planning", undefined, { visibility: "hidden" }] });
  expect(pi.calls.filter((call) => call.method === "list").map((call) => (call.args[0] as { visibility?: string }).visibility)).toEqual(["hidden", "listed"]);
  expect(hidden.items.map((thread) => thread.id)).not.toContain(id("claude-work"));
  expect(listed.items.map((thread) => thread.id)).toContain(id("claude-work"));
});

test("a renamed moved thread shows its new name, also after a restart; a refused name keeps the old one", async () => {
  const pi = fakePi();
  const directory = storeDirectory();
  const engine = new PiThreadsEngine({ pi: pi.engine, store: await populatedStore(directory) });
  const planning = id("old-planning");

  const refusedCode = await rejectionCode(engine.rename(planning, " "));
  const afterRefusal = await engine.getSession(planning);
  await engine.rename(planning, "Roadmap");
  const renamed = await engine.getSession(planning);
  const restarted = new PiThreadsEngine({ pi: pi.engine, store: openThreadsStore(directory) });
  const afterRestart = await restarted.getSession(planning);

  expect(refusedCode).toBe("invalid_input");
  expect(afterRefusal.title).toBe("Planning");
  expect(renamed.title).toBe("Roadmap");
  expect(afterRestart).toMatchObject({ id: "old-planning", title: "Roadmap", harnessSessionId: "pi-planning" });
});

test("an open event stream shows a moved thread's new name while the frozen index cannot be read", async () => {
  const pi = fakePi();
  const updated = (title: string): EngineEvent => ({
    cursor: title as Cursor,
    session: id("pi-planning"),
    at: AT,
    type: "session.updated",
    summary: summary("pi-planning", { title }),
  });
  pi.events.push(updated("first prompt"), updated("Roadmap"));
  const store = await populatedStore();
  store.frozenIndex = () => Promise.reject(new EngineError("unavailable", "no frozen index"));
  const engine = new PiThreadsEngine({ pi: pi.engine, store });
  const stream = engine.events({ all: true })[Symbol.asyncIterator]();

  const beforeRename = await stream.next();
  await engine.rename(id("old-planning"), "Roadmap");
  const afterRename = await stream.next();

  expect(beforeRename.value).toMatchObject({ session: "old-planning", summary: { title: "Planning" } });
  expect(afterRename.value).toMatchObject({ session: "old-planning", summary: { title: "Roadmap" } });
});

test("a rename the store could not record fails, and a retry records it", async () => {
  const pi = fakePi();
  const directory = storeDirectory();
  const store = await populatedStore(directory);
  const blankTitle = store.blankMovedTitle;
  store.blankMovedTitle = () => Promise.reject(new Error("disk full"));
  const engine = new PiThreadsEngine({ pi: pi.engine, store });
  const planning = id("old-planning");

  await expect(engine.rename(planning, "Roadmap")).rejects.toThrow("disk full");
  store.blankMovedTitle = blankTitle;
  await engine.rename(planning, "Roadmap");

  const restarted = new PiThreadsEngine({ pi: pi.engine, store: openThreadsStore(directory) });
  expect((await restarted.getSession(planning)).title).toBe("Roadmap");
});

test("only a frozen thread is told frozen", async () => {
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: await populatedStore() });

  const frozen = await engine.isFrozen(id("claude-work"));
  const moved = await engine.isFrozen(id("old-planning"));
  const native = await engine.isFrozen(id("pi-terminal"));

  expect({ frozen, moved, native }).toEqual({ frozen: true, moved: false, native: false });
});

test("a moved thread whose Pi session is gone is not found and not listed", async () => {
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: await populatedStore() });

  const code = await rejectionCode(engine.getSession(id("old-gone")));
  const listed = await allListed(engine, 50);

  expect(code).toBe("not_found");
  expect(listed).not.toContain("old-gone");
});

test("without a frozen folder an unknown id answers not_found and the store is read once", async () => {
  const store = openThreadsStore(storeDirectory());
  const readIndex = store.frozenIndex;
  let indexReadCount = 0;
  store.frozenIndex = () => {
    indexReadCount += 1;
    return readIndex();
  };
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store });

  const firstCode = await rejectionCode(engine.getSession(id("claude-work")));
  const secondCode = await rejectionCode(engine.getSession(id("claude-work")));
  const listed = await allListed(engine, 50);

  expect([firstCode, secondCode]).toEqual(["not_found", "not_found"]);
  expect(listed).toEqual(["pi-planning", "pi-terminal"]);
  expect(indexReadCount).toBe(1);
});

test("with a frozen folder lacking its index Pi's threads are served and an id Pi does not know is unavailable", async () => {
  const directory = storeDirectory();
  mkdirSync(join(directory, "frozen-threads"));
  await writeJson(join(directory, "moved-threads.json"), { moved: { "old-planning": { piSession: "pi-planning", title: "Planning" } } });
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: openThreadsStore(directory) });

  const listed = await allListed(engine, 50);
  const harnesses = (await engine.harnesses()).map((harness) => String(harness.id));
  const known = await engine.getSession(id("pi-terminal"));
  const unknownCode = await rejectionCode(engine.getSession(id("claude-work")));

  expect(listed).toEqual(["old-planning", "pi-terminal"]);
  expect(harnesses).toEqual(["pi-bare"]);
  expect(known.id).toBe(id("pi-terminal"));
  expect(unknownCode).toBe("unavailable");
});

test("a thread directory that failed to read is read again on the next use", async () => {
  const directory = storeDirectory();
  mkdirSync(join(directory, "frozen-threads"));
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: openThreadsStore(directory) });

  const codeWhileMissing = await rejectionCode(engine.getSession(id("claude-work")));
  await populatedStore(directory);
  const readAgain = await engine.getSession(id("claude-work"));

  expect(codeWhileMissing).toBe("unavailable");
  expect(readAgain.title).toBe("Claude work");
});

test("a broken moved threads file makes every call unavailable", async () => {
  const directory = storeDirectory();
  await populatedStore(directory);
  writeFileSync(join(directory, "moved-threads.json"), "not json");
  const engine = new PiThreadsEngine({ pi: fakePi().engine, store: openThreadsStore(directory) });

  const codes = {
    list: await rejectionCode(engine.list()),
    search: await rejectionCode(engine.search("Terminal")),
    harnesses: await rejectionCode(engine.harnesses()),
    piThread: await rejectionCode(engine.getSession(id("pi-terminal"))),
    frozenThread: await rejectionCode(engine.transcript(id("claude-work"))),
    awaitTurn: await rejectionCode(engine.awaitTurn("turn" as TurnId)),
    image: await rejectionCode(engine.image(CLAUDE_IMAGE)),
    answerDialog: await rejectionCode(engine.answerDialog("request", { cancelled: true })),
  };

  expect(Object.values(codes)).toEqual(Array(8).fill("unavailable"));
});

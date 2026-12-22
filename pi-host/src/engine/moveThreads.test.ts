/**
 * The one-time move over two in-memory fake engines and a temp threads store: which thread becomes an alias, which is
 * frozen, that marks are seeded once, that a re-run only adds, that a failing engine leaves the store as it was, and
 * that the retired engine is only read.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  EngineError,
  type Engine,
  type Harness,
  type HarnessId,
  type ImageId,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { moveThreads } from "./moveThreads.ts";
import { openThreadsStore, type ThreadsStore } from "./threadsStore.ts";

const READ_METHODS = new Set(["harnesses", "list", "getSession", "search", "transcript", "image", "checkpoints", "contextUsage"]);

/** An engine holding sessions, transcripts and images in memory; it records every call and fails those named in `failing`. */
class FakeEngine {
  readonly calledMethods: string[] = [];
  readonly failing = new Set<string>();
  readonly transcripts = new Map<string, TranscriptItem[]>();
  readonly images = new Map<string, Uint8Array>();

  constructor(
    readonly sessions: SessionSummary[],
    private readonly harnessIds: string[],
  ) {}

  readonly engine = new Proxy({} as Engine, {
    get: (_target, method) => {
      if (method === "then" || typeof method !== "string") return undefined;
      const operation = (this as unknown as Record<string, (...args: unknown[]) => unknown>)[`op_${method}`];
      return async (...args: unknown[]) => {
        this.calledMethods.push(method);
        if (this.failing.has(method)) throw new EngineError("unavailable", `${method} is unreachable`);
        if (operation === undefined) throw new Error(`the fake engine has no ${method}`);
        return operation.apply(this, args);
      };
    },
  });

  op_harnesses(): Harness[] {
    return this.harnessIds.map((id) => ({ id: id as HarnessId, label: `${id} label`, capabilities: new Set(), models: [] }));
  }

  op_list(opts: { cursor?: string; limit?: number } = {}) {
    return page(this.sessions, opts);
  }

  op_transcript(id: string, opts: { cursor?: string; limit?: number } = {}) {
    return page(this.transcripts.get(id) ?? [], opts);
  }

  op_image(id: string): Uint8Array {
    const bytes = this.images.get(id);
    if (bytes === undefined) throw new EngineError("not_found", `no image ${id}`);
    return bytes;
  }

  op_archive(id: string, archived: boolean) {
    this.session(id).archived = archived;
  }

  op_pin(id: string, pinned: boolean) {
    this.session(id).pinned = pinned;
  }

  private session(id: string): SessionSummary {
    const session = this.sessions.find((candidate) => candidate.id === id);
    if (session === undefined) throw new EngineError("not_found", `no session ${id}`);
    return session;
  }
}

/** Pages of `limit` (all without), the cursor the offset. */
function page<Item>(items: Item[], opts: { cursor?: string; limit?: number }) {
  const start = Number(opts.cursor ?? 0);
  const end = Math.min(items.length, opts.limit === undefined ? items.length : start + opts.limit);
  return { items: items.slice(start, end), nextCursor: end < items.length ? String(end) : null };
}

function summary(id: string, fields: Partial<SessionSummary> = {}): SessionSummary {
  return {
    id: id as SessionId,
    harness: "pi" as HarnessId,
    model: "model" as ModelId,
    thinking: null,
    workspace: "/work",
    title: `title of ${id}`,
    createdAt: "2024-01-01T00:00:00.000Z",
    updatedAt: "2024-01-02T00:00:00.000Z",
    status: "idle",
    archived: false,
    pinned: false,
    ...fields,
  };
}

const directories: string[] = [];

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function temporaryStore(): { store: ThreadsStore; directory: string } {
  const directory = mkdtempSync(join(tmpdir(), "move-threads-"));
  directories.push(directory);
  return { store: openThreadsStore(directory), directory };
}

/** Every file of the store with its content. */
function storeFiles(directory: string): Record<string, string> {
  const files = readdirSync(directory, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return Object.fromEntries(files.map((file) => {
    const path = join(file.parentPath, file.name);
    return [path, readFileSync(path, "base64")];
  }));
}

/** A retired engine with a Pi thread `old-1` continued by Pi session `pi-1` (archived and pinned there) and a claude thread. */
function engines() {
  const retired = new FakeEngine(
    [
      summary("old-1", { title: "Old title", harnessSessionId: "pi-1", archived: true, pinned: true }),
      summary("claude-1", { harness: "claude-bare" as HarnessId, harnessSessionId: "claude-native" }),
    ],
    ["pi", "claude-bare"],
  );
  const pi = new FakeEngine([summary("pi-1", { title: "Pi title" })], ["pi"]);
  return { retired, pi };
}

test("a thread whose harness session Pi lists becomes an alias with the old title and Pi's marks", async () => {
  const { retired, pi } = engines();
  const { store } = temporaryStore();

  await moveThreads(retired.engine, pi.engine, store);

  expect(await store.movedThreads()).toEqual({ "old-1": { piSession: "pi-1" as SessionId, title: "Old title" } });
  expect(pi.sessions[0]).toMatchObject({ archived: true, pinned: true });
  expect((await store.frozenIndex()).threads.map((thread) => thread.id)).toEqual(["claude-1" as SessionId]);
});

test("of two threads naming one Pi session the import copy moves and the other is frozen", async () => {
  const retired = new FakeEngine(
    [summary("first-listed", { harnessSessionId: "pi-2" }), summary("pi-2", { harnessSessionId: "pi-2" })],
    ["pi"],
  );
  const pi = new FakeEngine([summary("pi-2")], ["pi"]);
  const { store } = temporaryStore();

  const result = await moveThreads(retired.engine, pi.engine, store);

  expect(Object.keys(await store.movedThreads())).toEqual(["pi-2"]);
  expect((await store.frozenIndex()).threads.map((thread) => thread.id)).toEqual(["first-listed" as SessionId]);
  expect(result).toEqual({ moved: 1, frozen: 1 });
});

test("a claude thread is frozen with its whole transcript, its images and its harness", async () => {
  const { retired, pi } = engines();
  const turn = "turn-1" as TurnId;
  const userImage = "user-image" as ImageId;
  const toolImage = "tool-image" as ImageId;
  const transcript: TranscriptItem[] = [
    { id: "1", turn, at: "2024-01-01T00:00:00.000Z", type: "user", content: [{ type: "image", image: { id: userImage, mimeType: "image/png" } }] },
    ...Array.from({ length: 600 }, (_, index): TranscriptItem => ({ id: `text-${index}`, turn, at: "2024-01-01T00:00:01.000Z", type: "assistant", text: `${index}` })),
    { id: "2", turn, at: "2024-01-01T00:00:02.000Z", type: "tool_result", callId: "call", output: "", isError: false, images: [{ id: toolImage, mimeType: "image/png" }] },
  ];
  retired.transcripts.set("claude-1", transcript);
  retired.images.set(userImage, new Uint8Array([1, 2]));
  retired.images.set(toolImage, new Uint8Array([3]));
  const { store } = temporaryStore();

  await moveThreads(retired.engine, pi.engine, store);

  expect(await store.frozenTranscript("claude-1")).toEqual(transcript);
  expect(await store.frozenImage(userImage)).toEqual(new Uint8Array([1, 2]));
  expect(await store.frozenImage(toolImage)).toEqual(new Uint8Array([3]));
  expect(await store.frozenIndex()).toEqual({
    harnesses: [{ id: "claude-bare" as HarnessId, label: "claude-bare label" }],
    threads: [retired.sessions[1]!],
  });
});

test("a second run adds a new thread, keeps the aliases and seeds no mark again", async () => {
  const { retired, pi } = engines();
  const { store } = temporaryStore();
  await moveThreads(retired.engine, pi.engine, store);
  pi.sessions[0]!.archived = false;
  retired.sessions[0]!.title = "Renamed";
  retired.sessions.push(summary("old-3", { harnessSessionId: "pi-3", pinned: true }), summary("claude-2", { harness: "claude-bare" as HarnessId }));
  pi.sessions.push(summary("pi-3"));
  pi.calledMethods.length = 0;

  const result = await moveThreads(retired.engine, pi.engine, store);

  expect(await store.movedThreads()).toEqual({
    "old-1": { piSession: "pi-1" as SessionId, title: "Renamed" },
    "old-3": { piSession: "pi-3" as SessionId, title: "title of old-3" },
  });
  expect(pi.calledMethods.filter((method) => method === "archive" || method === "pin")).toEqual(["pin"]);
  expect(pi.sessions[0]!.archived).toBe(false);
  expect(result).toEqual({ moved: 2, frozen: 2 });
});

test.each([
  ["the retired engine's listing", "retired", "list"],
  ["the retired engine's images", "retired", "image"],
  ["the Pi engine's listing", "pi", "list"],
])("%s unreachable leaves the store as it was", async (_case, engineName, method) => {
  const { retired, pi } = engines();
  retired.transcripts.set("claude-1", [
    { id: "1", turn: "turn-1" as TurnId, at: "2024-01-01T00:00:00.000Z", type: "user", content: [{ type: "image", image: { id: "image" as ImageId, mimeType: "image/png" } }] },
  ]);
  const { store, directory } = temporaryStore();
  await moveThreads(retired.engine, pi.engine, store);
  const filesBefore = storeFiles(directory);
  retired.sessions.push(summary("old-2", { harnessSessionId: "pi-2", archived: true }), summary("claude-2", { harness: "claude-bare" as HarnessId }));
  pi.sessions.push(summary("pi-2"));
  (engineName === "retired" ? retired : pi).failing.add(method);

  await expect(moveThreads(retired.engine, pi.engine, store)).rejects.toMatchObject({ code: "unavailable" });

  expect(storeFiles(directory)).toEqual(filesBefore);
  expect(pi.sessions.find((session) => session.id === "pi-2")!.archived).toBe(false);
});

test("only read methods of the retired engine are called", async () => {
  const { retired, pi } = engines();
  retired.sessions[0]!.archived = false;
  retired.transcripts.set("claude-1", [
    { id: "1", turn: "turn-1" as TurnId, at: "2024-01-01T00:00:00.000Z", type: "user", content: [{ type: "image", image: { id: "image" as ImageId, mimeType: "image/png" } }] },
  ]);
  const { store } = temporaryStore();

  await moveThreads(retired.engine, pi.engine, store);
  await moveThreads(retired.engine, pi.engine, store);

  const nonReadMethods = retired.calledMethods.filter((method) => !READ_METHODS.has(method));
  expect(retired.calledMethods).toContain("image");
  expect(nonReadMethods).toEqual([]);
});

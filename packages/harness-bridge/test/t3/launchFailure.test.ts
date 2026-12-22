// createSession's wait for the launch's workspace preparation, against a fake of the fork's wire: a preparation that
// fails before the workspace record rejects `invalid_input` with the fork's message, a recorded one resolves.
// No real server can fail a preparation before that record without a race, so the fork's wire, a boundary this
// repository does not own, is faked here. Item shapes: the fork's `docs/gigachad/engine.md`, "Failed launch
// preparation".
import { expect, test } from "bun:test";

import { EngineError, type HarnessId, type ModelId, type SessionSummary } from "harness-bridge";

import { T3Engine } from "../../src/t3/engine";
import type { Wire } from "../../src/t3/wire";

const WORKSPACE = "/workspace";
const PROJECT_ID = "project-1";
const CREATED_AT = "2026-01-01T00:00:00.000Z";
const RECORDED_AT = "2026-01-01T00:00:01.000Z";
const FAILURE_MESSAGE = "Workspace preparation failed during resolve project: Project no longer exists.";
const HTTP_NO_CONTENT = 204;
const TEST_TIMEOUT_MS = 5_000;

const EMPTY_DEFINITION = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type StreamItem = Record<string, unknown>;

function threadOf(threadId: string, updatedAt: string) {
  return {
    id: threadId,
    projectId: PROJECT_ID,
    title: "New session",
    providerInstanceId: "pi-bare",
    modelSelection: { instanceId: "pi-bare", model: "fake/echo" },
    worktreePath: WORKSPACE,
    lineage: { parentThreadId: null },
    createdAt: CREATED_AT,
    updatedAt,
    archivedAt: null,
  };
}

/** The fork's item for a failed run-less launch preparation. */
function preparationFailedItem(threadId: string) {
  return {
    id: `turn-item:launch:command-1:preparation-failed`,
    threadId,
    runId: null,
    nodeId: null,
    providerThreadId: null,
    providerTurnId: null,
    nativeItemRef: null,
    parentItemId: null,
    ordinal: 0,
    status: "failed",
    title: "Workspace preparation failed",
    startedAt: CREATED_AT,
    completedAt: CREATED_AT,
    updatedAt: CREATED_AT,
    type: "error",
    failure: { class: "validation_error", retryable: false, message: FAILURE_MESSAGE },
  };
}

function snapshot(threadId: string, turnItems: unknown[] = []): StreamItem {
  return { kind: "snapshot", snapshotSequence: 1, projection: { thread: threadOf(threadId, CREATED_AT), runs: [], providerThreads: [], turnItems } };
}

function event(type: string, payload: unknown): StreamItem {
  return { kind: "event", sequence: 2, event: { type, payload } };
}

/** A fake of the fork's wire for one launch: the thread's stream plays `streamOf(threadId)`, then stays open. */
function fakeForkWire(streamOf: (threadId: string) => StreamItem[]): Wire {
  let launchedThreadId = "";
  return {
    isClosed: false,
    async http(path) {
      if (path === "/api/orchestration/shell") {
        return Response.json({ projects: [{ id: PROJECT_ID, workspaceRoot: WORKSPACE }] });
      }
      return new Response(null, { status: HTTP_NO_CONTENT });
    },
    async call<Result>(tag: string, payload: unknown): Promise<Result> {
      if (tag === "orchestration.launchThread") {
        launchedThreadId = (payload as { threadId: string }).threadId;
        return { projection: { thread: threadOf(launchedThreadId, CREATED_AT), runs: [], providerThreads: [] } } as Result;
      }
      if (tag === "orchestration.getThreadProjection") {
        return { thread: threadOf(launchedThreadId, RECORDED_AT), runs: [], providerThreads: [] } as Result;
      }
      throw new Error(`The fake fork wire has no RPC ${tag}`);
    },
    async *stream<Value>(): AsyncIterable<Value> {
      for (const item of streamOf(launchedThreadId)) yield item as Value;
      await new Promise(() => {});
    },
    close() {},
  };
}

function createSession(wire: Wire): Promise<SessionSummary> {
  return new T3Engine(wire).createSession({
    agent: EMPTY_DEFINITION,
    harness: "pi-bare" as HarnessId,
    model: "fake/echo" as ModelId,
    workspace: WORKSPACE,
  });
}

const FAILED_PREPARATIONS: [string, (threadId: string) => StreamItem[]][] = [
  ["as an event before the record", (threadId) => [snapshot(threadId), event("turn-item.updated", preparationFailedItem(threadId))]],
  ["in the snapshot", (threadId) => [snapshot(threadId, [preparationFailedItem(threadId)])]],
];

test.each(FAILED_PREPARATIONS)(
  "a failed launch preparation %s rejects createSession as invalid_input with the fork's message",
  async (_case, streamOf) => {
    const error = await createSession(fakeForkWire(streamOf)).catch((rejection: unknown) => rejection);
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code: "invalid_input", message: FAILURE_MESSAGE });
  },
  TEST_TIMEOUT_MS,
);

test(
  "a recorded workspace without a failure resolves createSession",
  async () => {
    const streamOf = (threadId: string) => [snapshot(threadId), event("thread.metadata-updated", { threadId })];
    const session = await createSession(fakeForkWire(streamOf));
    expect(session.workspace).toBe(WORKSPACE);
  },
  TEST_TIMEOUT_MS,
);

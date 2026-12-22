/**
 * The threads store in a temp directory: aliases keep their Pi session, frozen threads read back whole, and each half
 * fails `unavailable` on its own without affecting the other.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  EngineError,
  type HarnessId,
  type ImageId,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { openThreadsStore } from "./threadsStore.ts";

const directories: string[] = [];

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function temporaryDirectory(): string {
  const directory = mkdtempSync(join(tmpdir(), "threads-store-"));
  directories.push(directory);
  return directory;
}

async function rejectionCode(promise: Promise<unknown>): Promise<string> {
  const error = await promise.then(
    () => undefined,
    (reason: unknown) => reason,
  );
  if (!(error instanceof EngineError)) throw new Error(`expected an EngineError, got ${String(error)}`);
  return error.code;
}

const harness = "claude-bare" as HarnessId;
const image = "image/with:odd?chars" as ImageId;
const summary = {
  id: "thread-1" as SessionId,
  harness,
  model: "claude" as ModelId,
  thinking: null,
  workspace: "/work",
  title: "Frozen",
  createdAt: "2024-01-01T00:00:00.000Z",
  updatedAt: "2024-01-02T00:00:00.000Z",
} as SessionSummary;
const transcript: TranscriptItem[] = [
  { id: "item-1", turn: "turn-1" as TurnId, at: summary.createdAt, type: "user", content: [{ type: "image", image: { id: image, mimeType: "image/png" } }] },
  { id: "item-2", turn: "turn-1" as TurnId, at: summary.updatedAt, type: "assistant", text: "Hello" },
];

test("an alias keeps its Pi session on a second record and takes the new title", async () => {
  const store = openThreadsStore(temporaryDirectory());

  const isFirstNew = await store.recordMovedThread("old", { piSession: "pi-a" as SessionId, title: "First" });
  const isSecondNew = await store.recordMovedThread("old", { piSession: "pi-b" as SessionId, title: "Renamed" });

  expect([isFirstNew, isSecondNew]).toEqual([true, false]);
  expect(await store.movedThreads()).toEqual({ old: { piSession: "pi-a" as SessionId, title: "Renamed" } });
});

test("a frozen thread written and indexed reads back with its transcript and image", async () => {
  const directory = temporaryDirectory();
  const bytes = new Uint8Array([1, 2, 3]);
  const writer = openThreadsStore(directory);
  await writer.writeFrozenThread({ summary, transcript, images: new Map([[image, bytes]]) });
  await writer.writeFrozenIndex({ harnesses: [{ id: harness, label: "Claude" }], threads: [summary] });

  const reader = openThreadsStore(directory);
  expect(await reader.frozenIndex()).toEqual({ harnesses: [{ id: harness, label: "Claude" }], threads: [summary] });
  expect(await reader.frozenTranscript(summary.id)).toEqual(transcript);
  expect(await reader.frozenImage(image)).toEqual(bytes);
  expect(await reader.frozenImage("unknown" as ImageId)).toBeUndefined();
});

test("a missing moved file is empty, a broken one rejects unavailable while the frozen half still reads", async () => {
  const directory = temporaryDirectory();
  const store = openThreadsStore(directory);
  expect(await store.movedThreads()).toEqual({});

  await store.writeFrozenIndex({ harnesses: [], threads: [summary] });
  writeFileSync(join(directory, "moved-threads.json"), "{ broken");

  expect(await rejectionCode(store.movedThreads())).toBe("unavailable");
  expect((await store.frozenIndex()).threads).toEqual([summary]);
});

test("a missing frozen index rejects unavailable while the moved half still reads", async () => {
  const directory = temporaryDirectory();
  const store = openThreadsStore(directory);
  await store.recordMovedThread("old", { piSession: "pi-a" as SessionId, title: "Moved" });

  expect(await rejectionCode(store.frozenIndex())).toBe("unavailable");
  expect(await rejectionCode(store.frozenTranscript(summary.id))).toBe("unavailable");
  expect(await rejectionCode(store.frozenImage(image))).toBe("unavailable");
  expect(Object.keys(await store.movedThreads())).toEqual(["old"]);

  mkdirSync(join(directory, "frozen-threads"));
  expect(await rejectionCode(store.frozenIndex())).toBe("unavailable");
});

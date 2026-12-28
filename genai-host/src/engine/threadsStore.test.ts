/** The threads store over files in a temp directory. */
import { afterEach, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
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
import { writeAtomically } from "../json.ts";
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

const hashed = (id: string) => createHash("sha256").update(id).digest("hex");

function writeJson(path: string, content: object): Promise<void> {
  return writeAtomically(path, JSON.stringify({ version: 1, ...content }));
}

test("frozen threads read back with their transcripts and images", async () => {
  const directory = temporaryDirectory();
  const frozen = join(directory, "frozen-threads");
  const bytes = new Uint8Array([1, 2, 3]);
  const index = { harnesses: [{ id: harness, label: "Claude" }], threads: [summary] };
  await writeJson(join(frozen, "index.json"), index);
  await writeJson(join(frozen, "transcripts", `${hashed(summary.id)}.json`), { transcript });
  await writeAtomically(join(frozen, "images", hashed(image)), bytes);

  const store = openThreadsStore(directory);

  expect(await store.frozenIndex()).toEqual(index);
  expect(await store.frozenTranscript(summary.id)).toEqual(transcript);
  expect(await store.frozenImage(image)).toEqual(bytes);
  expect(await store.frozenImage("unknown" as ImageId)).toBeUndefined();
});

test("without the frozen folder there are no frozen threads and no image", async () => {
  const store = openThreadsStore(temporaryDirectory());

  expect(await store.frozenIndex()).toEqual({ harnesses: [], threads: [] });
  expect(await store.frozenImage(image)).toBeUndefined();
});

test("a frozen folder without index, a broken index and a missing transcript reject unavailable", async () => {
  const directory = temporaryDirectory();
  mkdirSync(join(directory, "frozen-threads"));
  const store = openThreadsStore(directory);

  expect(await rejectionCode(store.frozenIndex())).toBe("unavailable");
  expect(await rejectionCode(store.frozenTranscript(summary.id))).toBe("unavailable");

  await writeAtomically(join(directory, "frozen-threads", "index.json"), "{ broken");
  expect(await rejectionCode(store.frozenIndex())).toBe("unavailable");
});

test("a missing moved file is empty, a broken one rejects unavailable while the frozen half still reads", async () => {
  const directory = temporaryDirectory();
  const store = openThreadsStore(directory);
  expect(await store.movedThreads()).toEqual({});

  await writeAtomically(join(directory, "moved-threads.json"), "{ broken");

  expect(await rejectionCode(store.movedThreads())).toBe("unavailable");
  expect((await store.frozenIndex()).threads).toEqual([]);
});

test("blanking titles at the same time keeps every alias and blanks only the named threads", async () => {
  const directory = temporaryDirectory();
  const moved = Object.fromEntries(["a", "b", "c"].map((name) => [name, { piSession: `pi-${name}`, title: name }]));
  await writeJson(join(directory, "moved-threads.json"), { moved });
  const store = openThreadsStore(directory);

  await Promise.all([store.blankMovedTitle("a"), store.blankMovedTitle("b")]);

  expect(await openThreadsStore(directory).movedThreads()).toEqual({
    a: { piSession: "pi-a" as SessionId, title: "" },
    b: { piSession: "pi-b" as SessionId, title: "" },
    c: { piSession: "pi-c" as SessionId, title: "c" },
  });
  expect(await rejectionCode(store.blankMovedTitle("unknown"))).toBe("unavailable");
});

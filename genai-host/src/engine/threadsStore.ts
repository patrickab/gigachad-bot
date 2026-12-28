/**
 * The files of the retired engine's threads: which of them a Pi session continues ("moved") and read-only copies of the
 * others ("frozen"). Reading a lost or broken file rejects `unavailable`.
 */
import { createHash } from "node:crypto";
import { stat } from "node:fs/promises";
import { join } from "node:path";
import {
  EngineError,
  type HarnessId,
  type ImageId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
} from "harness-bridge";
import { stateDir } from "../auth.ts";
import { isRecord, readIfPresent, writeAtomically } from "../json.ts";

/** Shared by every genai-host of the host. */
export const THREADS_STORE_DIRECTORY = `${stateDir}/threads`;

/** A blank `title` leaves the Pi session's own title in place. */
export type MovedThread = { piSession: SessionId; title: string };
export type FrozenHarness = { id: HarnessId; label: string };
export type FrozenIndex = { harnesses: FrozenHarness[]; threads: SessionSummary[] };

export type ThreadsStore = {
  /** By old thread id. */
  movedThreads(): Promise<Record<string, MovedThread>>;
  blankMovedTitle(threadId: string): Promise<void>;
  /** Empty on a machine that froze no threads. */
  frozenIndex(): Promise<FrozenIndex>;
  /** Oldest item first. */
  frozenTranscript(threadId: string): Promise<TranscriptItem[]>;
  frozenImage(image: ImageId): Promise<Uint8Array | undefined>;
};

const STORE_VERSION = 1;

type MovedFile = { version: typeof STORE_VERSION; moved: Record<string, MovedThread> };
type FrozenIndexFile = { version: typeof STORE_VERSION } & FrozenIndex;
type TranscriptFile = { version: typeof STORE_VERSION; transcript: TranscriptItem[] };

export function openThreadsStore(directory: string = THREADS_STORE_DIRECTORY): ThreadsStore {
  const movedPath = join(directory, "moved-threads.json");
  const frozenDirectory = join(directory, "frozen-threads");
  const frozenIndexPath = join(frozenDirectory, "index.json");
  const transcriptPath = (threadId: string) => join(frozenDirectory, "transcripts", `${fileName(threadId)}.json`);
  const imagePath = (image: ImageId) => join(frozenDirectory, "images", fileName(image));

  let pendingWrite: Promise<void> = Promise.resolve();

  async function movedThreads(): Promise<Record<string, MovedThread>> {
    const text = await readText(movedPath, "the moved threads");
    if (text === undefined) return {};
    return parseStoreFile(text, movedPath, isMovedFile).moved;
  }

  async function blankTitle(threadId: string): Promise<void> {
    const moved = await movedThreads();
    const thread = moved[threadId];
    if (thread === undefined) throw unavailable(`thread ${threadId} is missing from ${movedPath}`);
    moved[threadId] = { ...thread, title: "" };
    await writeAtomically(movedPath, JSON.stringify({ version: STORE_VERSION, moved } satisfies MovedFile));
  }

  return {
    movedThreads,

    blankMovedTitle(threadId) {
      // One write at a time: each rewrites the whole file
      const write = pendingWrite.then(() => blankTitle(threadId));
      pendingWrite = write.catch(() => undefined);
      return write;
    },

    async frozenIndex() {
      const text = await readText(frozenIndexPath, "the frozen threads");
      if (text === undefined) {
        if (await isMissing(frozenDirectory)) return { harnesses: [], threads: [] };
        throw unavailable(`the frozen threads are missing (${frozenIndexPath})`);
      }
      const { harnesses, threads } = parseStoreFile(text, frozenIndexPath, isFrozenIndexFile);
      return { harnesses, threads };
    },

    async frozenTranscript(threadId) {
      const path = transcriptPath(threadId);
      const what = `the transcript of frozen thread ${threadId}`;
      const text = await readText(path, what);
      if (text === undefined) throw unavailable(`${what} is missing (${path})`);
      return parseStoreFile(text, path, isTranscriptFile).transcript;
    },

    async frozenImage(image) {
      try {
        return await readIfPresent(imagePath(image), "bytes");
      } catch (error) {
        throw unavailable(`the frozen image ${image} cannot be read: ${messageOf(error)}`);
      }
    },
  };
}

// Hashed: an id may hold characters a file name cannot
function fileName(id: string): string {
  return createHash("sha256").update(id).digest("hex");
}

async function readText(path: string, what: string): Promise<string | undefined> {
  try {
    return await readIfPresent(path);
  } catch (error) {
    throw unavailable(`${what} cannot be read (${path}): ${messageOf(error)}`);
  }
}

async function isMissing(directory: string): Promise<boolean> {
  try {
    await stat(directory);
    return false;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return true;
    throw unavailable(`the frozen threads cannot be read (${directory}): ${messageOf(error)}`);
  }
}

function parseStoreFile<T>(text: string, path: string, isExpectedShape: (value: unknown) => value is T): T {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw unavailable(`${path} is no valid JSON: ${messageOf(error)}`);
  }
  if (!isExpectedShape(parsed)) throw unavailable(`${path} is not a version ${STORE_VERSION} file of the threads store`);
  return parsed;
}

function isMovedFile(value: unknown): value is MovedFile {
  return isVersioned(value) && isRecord(value.moved) && Object.values(value.moved).every(isMovedThread);
}

function isMovedThread(value: unknown): value is MovedThread {
  return isRecord(value) && typeof value.piSession === "string" && typeof value.title === "string";
}

function isFrozenIndexFile(value: unknown): value is FrozenIndexFile {
  return isVersioned(value) && Array.isArray(value.harnesses) && Array.isArray(value.threads);
}

function isTranscriptFile(value: unknown): value is TranscriptFile {
  return isVersioned(value) && Array.isArray(value.transcript);
}

function isVersioned(value: unknown): value is Record<string, unknown> {
  return isRecord(value) && value.version === STORE_VERSION;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function unavailable(message: string): EngineError {
  return new EngineError("unavailable", `Stored threads are unavailable: ${message}`);
}

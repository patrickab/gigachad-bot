/**
 * The store of what the retired engine leaves behind for pi-host: moved threads (an old thread id kept as an alias of
 * the Pi session that continues it) and frozen threads (read-only listing, transcripts and images of every other one).
 *
 * - Consumes: harness-bridge's engine types and `EngineError`; `stateDir` of `../auth.ts` for the default directory
 * - Provides: `openThreadsStore`, read by pi-host's engine; nothing writes the store at runtime and nothing else knows
 *   its files
 *
 * Files under the store directory, each written whole (temp file, then rename):
 * - `moved-threads.json`: `{ version: 1, moved }`, old thread id -> `MovedThread`
 * - `frozen-threads/index.json`: `{ version: 1, harnesses, threads }`
 * - `frozen-threads/transcripts/<sha256 of thread id>.json`: `{ version: 1, transcript }`
 * - `frozen-threads/images/<sha256 of image id>`: the image's bytes; hashed names keep any id a safe file name
 *
 * Invariants:
 * - An alias is never removed and never points to another Pi session once written; a record only replaces its title
 * - A missing moved file is an empty map; a broken one rejects `unavailable`. The frozen reads reject `unavailable` on
 *   their own failures (missing index, transcript or directory) and never touch the moved file, and vice versa
 * - Writes of one store are serialised, so concurrent records never lose an alias
 */
import { createHash } from "node:crypto";
import { mkdir, readFile, rename, stat, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import {
  EngineError,
  type HarnessId,
  type ImageId,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
} from "harness-bridge";
import { stateDir } from "../auth.ts";

/** One store for every pi-host of the host. */
export const THREADS_STORE_DIRECTORY = `${stateDir}/threads`;

export type MovedThread = { piSession: SessionId; title: string };
export type FrozenHarness = { id: HarnessId; label: string };
export type FrozenIndex = { harnesses: FrozenHarness[]; threads: SessionSummary[] };
export type FrozenThread = { summary: SessionSummary; transcript: TranscriptItem[]; images: ReadonlyMap<ImageId, Uint8Array> };

export type ThreadsStore = {
  /** Old thread id -> its moved thread. `{}` when the file is missing. */
  movedThreads(): Promise<Record<string, MovedThread>>;
  /** Adds or updates one alias: an existing entry keeps its `piSession`, its title is replaced. Answers whether the entry is new. */
  recordMovedThread(threadId: string, moved: MovedThread): Promise<boolean>;
  /** Replaces one frozen thread's transcript and images. Not listed before `writeFrozenIndex` names it. */
  writeFrozenThread(thread: FrozenThread): Promise<void>;
  /** Replaces the list of frozen threads and their harnesses, atomically, as the last write of the threads' move. */
  writeFrozenIndex(index: FrozenIndex): Promise<void>;
  frozenIndex(): Promise<FrozenIndex>;
  /** The whole transcript, oldest first. */
  frozenTranscript(threadId: string): Promise<TranscriptItem[]>;
  /** undefined: no frozen thread has this image. */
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

  let pendingWrites: Promise<unknown> = Promise.resolve();
  /** Runs `write` after every earlier write of this store, whatever their outcome. */
  function serialised<T>(write: () => Promise<T>): Promise<T> {
    const result = pendingWrites.then(write, write);
    pendingWrites = result.catch(() => undefined);
    return result;
  }

  async function movedThreads(): Promise<Record<string, MovedThread>> {
    const text = await readText(movedPath, "the moved threads");
    if (text === undefined) return {};
    return parseStoreFile(text, movedPath, isMovedFile).moved;
  }

  async function frozenText(path: string, what: string): Promise<string> {
    const text = await readText(path, what);
    if (text === undefined) throw unavailable(`${what} are missing (${path})`);
    return text;
  }

  return {
    movedThreads,

    recordMovedThread: (threadId, moved) =>
      serialised(async () => {
        const movedByThread = await movedThreads();
        const known = movedByThread[threadId];
        movedByThread[threadId] = { piSession: known?.piSession ?? moved.piSession, title: moved.title };
        await writeWhole(movedPath, JSON.stringify({ version: STORE_VERSION, moved: movedByThread } satisfies MovedFile));
        return known === undefined;
      }),

    writeFrozenThread: ({ summary, transcript, images }) =>
      serialised(async () => {
        for (const [image, bytes] of images) await writeWhole(imagePath(image), bytes);
        const file: TranscriptFile = { version: STORE_VERSION, transcript };
        await writeWhole(transcriptPath(summary.id), JSON.stringify(file));
      }),

    writeFrozenIndex: (index) =>
      serialised(() => {
        const file: FrozenIndexFile = { version: STORE_VERSION, harnesses: index.harnesses, threads: index.threads };
        return writeWhole(frozenIndexPath, JSON.stringify(file));
      }),

    async frozenIndex() {
      const text = await frozenText(frozenIndexPath, "the frozen threads");
      const { harnesses, threads } = parseStoreFile(text, frozenIndexPath, isFrozenIndexFile);
      return { harnesses, threads };
    },

    async frozenTranscript(threadId) {
      const path = transcriptPath(threadId);
      const text = await frozenText(path, `the transcript of frozen thread ${threadId}`);
      return parseStoreFile(text, path, isTranscriptFile).transcript;
    },

    async frozenImage(image) {
      try {
        return new Uint8Array(await readFile(imagePath(image)));
      } catch (error) {
        if (!isMissingFile(error)) throw unavailable(`the frozen image ${image} cannot be read: ${messageOf(error)}`);
      }
      await assertFrozenStoreExists(frozenDirectory);
      return undefined;
    },
  };
}

/** A file name for any id: ids may hold characters a path cannot. */
function fileName(id: string): string {
  return createHash("sha256").update(id).digest("hex");
}

/** The file's text, undefined when it does not exist; any other failure rejects `unavailable`. */
async function readText(path: string, what: string): Promise<string | undefined> {
  try {
    return await readFile(path, "utf8");
  } catch (error) {
    if (isMissingFile(error)) return undefined;
    throw unavailable(`${what} cannot be read (${path}): ${messageOf(error)}`);
  }
}

async function assertFrozenStoreExists(frozenDirectory: string): Promise<void> {
  try {
    await stat(frozenDirectory);
  } catch (error) {
    throw unavailable(`the frozen threads are missing (${frozenDirectory}): ${messageOf(error)}`);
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

/** Writes `content` to a temp file beside `path`, then renames it over `path`, so readers see the old or the new file. */
async function writeWhole(path: string, content: string | Uint8Array): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  const temporaryPath = `${path}.${process.pid}.${crypto.randomUUID()}.tmp`;
  await writeFile(temporaryPath, content);
  await rename(temporaryPath, path);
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isMissingFile(error: unknown): boolean {
  return isRecord(error) && error.code === "ENOENT";
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function unavailable(message: string): EngineError {
  return new EngineError("unavailable", `Stored threads are unavailable: ${message}`);
}

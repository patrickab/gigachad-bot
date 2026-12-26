/**
 * JSON value checks and the file handling of genai-host's small state files, shared by every genai-host module.
 *
 * - Provides: `isRecord`, `asRecord`; `readIfPresent`, a read answering a missing file as undefined;
 *   `writeAtomically`, a whole-file write through a temporary file and rename; `jsonFileRecord`, a lazily loaded JSON
 *   state file written whole after each change
 *
 * Invariants:
 * - Only a missing file (ENOENT) counts as absent: every other read failure throws
 * - A reader of a file `writeAtomically` writes sees the old or the new content, never a part: the temporary file lies
 *   beside the target under a name unique per write, so concurrent writers never share one
 * - A `jsonFileRecord` writes in the order of its changes, so the file ends with the last one; its files are readable
 *   by their owner only
 */
import { randomUUID } from "node:crypto";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

/** State files may hold tokens. */
const OWNER_ONLY_FILE_MODE = 0o600;

/** True for a plain JSON object (not null, not an array). */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `value` when it is a plain JSON object, else an empty one. */
export function asRecord(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}

/** The file's text (or its bytes with `"bytes"`), undefined when it does not exist; any other failure throws. */
export async function readIfPresent(path: string): Promise<string | undefined>;
export async function readIfPresent(path: string, as: "bytes"): Promise<Uint8Array | undefined>;
export async function readIfPresent(path: string, as?: "bytes"): Promise<string | Uint8Array | undefined> {
  try {
    return as === "bytes" ? new Uint8Array(await readFile(path)) : await readFile(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
}

/** Write `content` to `path` whole (directory created, temporary file, then rename), with `mode` when given. */
export async function writeAtomically(path: string, content: string | Uint8Array, mode?: number): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  // Without the target's name, which may already be as long as a file name can be.
  const temporaryPath = join(dirname(path), `.${process.pid}.${randomUUID()}.tmp`);
  await writeFile(temporaryPath, content, mode === undefined ? {} : { mode });
  await rename(temporaryPath, path);
}

/** How a `jsonFileRecord` holds its value in memory and in its file. */
export type JsonFileFormat<T> = {
  /** The value of a missing file, and of a record without file. */
  empty(): T;
  /** The value of the file's parsed JSON; throws when the JSON has another shape. */
  fromJson(json: unknown, path: string): T;
  toJson(value: T): unknown;
};

export type JsonFileRecord<T> = {
  /** The value, read from the file on first use; always the same object. */
  value(): Promise<T>;
  /** Change the value in place with `update`, then write the file whole once earlier writes are done. */
  change(update: (value: T) => void): Promise<void>;
};

/** A value kept in the JSON file `path`, read on first use and written after each change; in memory without `path`. */
export function jsonFileRecord<T>(path: string | undefined, format: JsonFileFormat<T>): JsonFileRecord<T> {
  let loaded: Promise<T> | undefined;
  let pendingWrite: Promise<void> = Promise.resolve();
  const value = (): Promise<T> => (loaded ??= path === undefined ? Promise.resolve(format.empty()) : readValue(path, format));
  return {
    value,
    async change(update) {
      const current = await value();
      update(current);
      if (path === undefined) return;
      const content = JSON.stringify(format.toJson(current), null, 2);
      const write = pendingWrite.then(() => writeAtomically(path, content, OWNER_ONLY_FILE_MODE));
      pendingWrite = write.catch(() => undefined);
      await write;
    },
  };
}

async function readValue<T>(path: string, format: JsonFileFormat<T>): Promise<T> {
  const content = await readIfPresent(path);
  if (content === undefined) return format.empty();
  return format.fromJson(JSON.parse(content), path);
}

/** JSON value checks, and reading and writing genai-host's small state files. */
import { randomUUID } from "node:crypto";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

/** State files may hold tokens. */
const OWNER_ONLY_FILE_MODE = 0o600;

/** False for null and arrays. */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `value` when `isRecord` holds for it, else an empty object. */
export function asRecord(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}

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

export async function writeAtomically(path: string, content: string | Uint8Array, mode?: number): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  // Without the target's name, which may already be as long as a file name can be.
  const temporaryPath = join(dirname(path), `.${process.pid}.${randomUUID()}.tmp`);
  await writeFile(temporaryPath, content, mode === undefined ? {} : { mode });
  await rename(temporaryPath, path);
}

export type JsonFileFormat<T> = {
  empty(): T;
  /** Throws when the parsed JSON has another shape. */
  fromJson(json: unknown, path: string): T;
  toJson(value: T): unknown;
};

export type JsonFileRecord<T> = {
  /** Read from the file on first use; always the same object. */
  value(): Promise<T>;
  /** `update` changes the value in place; the file is then written. */
  change(update: (value: T) => void): Promise<void>;
};

/** A value kept in the JSON file `path`, readable by its owner only; in memory without `path`. */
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

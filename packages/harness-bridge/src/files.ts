// File helpers shared inside the package: writes that readers never see half done, reads that accept a missing file, and
// telling whether a file changed. A path that runs through a file counts as missing.
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { mkdir, open, readFile, rename, rm, stat } from "node:fs/promises";
import { dirname } from "node:path";

/** The byte ending each line of a JSONL file. */
export const NEWLINE = 0x0a;

export type FileStats = { inode: string; size: number; modifiedNanoseconds: string };

/** `null` when there is no file at `path`. */
export async function fileStats(path: string): Promise<FileStats | null> {
  const stats = await unlessMissing(stat(path, { bigint: true }));
  if (!stats?.isFile()) return null;
  return { inode: stats.ino.toString(), size: Number(stats.size), modifiedNanoseconds: stats.mtimeNs.toString() };
}

export function isUnchanged(previous: FileStats, current: FileStats): boolean {
  return (
    previous.inode === current.inode &&
    previous.size === current.size &&
    previous.modifiedNanoseconds === current.modifiedNanoseconds
  );
}

/** Whether the same file is larger now: an append, or also a rewrite in place. */
export function hasGrown(previous: FileStats, current: FileStats): boolean {
  return previous.inode === current.inode && current.size > previous.size;
}

/** Whether `path` can be looked at and is a file. */
export async function isFile(path: string): Promise<boolean> {
  return stat(path).then((entry) => entry.isFile(), () => false);
}

/** Bytes `[start, end)` of `path`; fewer when the file is shorter by now. */
export async function readBytes(path: string, start: number, end: number): Promise<Buffer> {
  const handle = await open(path, "r");
  try {
    const buffer = Buffer.alloc(end - start);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, start);
    return buffer.subarray(0, bytesRead);
  } finally {
    await handle.close();
  }
}

/**
 * `mode`: the file's permissions. `isSynced`: on disk before the rename, so that a power failure leaves the old file or
 * the new one, never an empty one.
 */
export async function writeFileByRename(
  file: string,
  content: string,
  options: { mode?: number; isSynced?: boolean } = {},
): Promise<void> {
  const temporaryFile = temporaryFileBeside(file);
  await mkdir(dirname(file), { recursive: true });
  try {
    const handle = await open(temporaryFile, "w", options.mode);
    try {
      await handle.writeFile(content);
      if (options.isSynced) await handle.sync();
    } finally {
      await handle.close();
    }
    await rename(temporaryFile, file);
  } catch (error) {
    await rm(temporaryFile, { force: true });
    throw error;
  }
}

export function writeFileByRenameSync(file: string, content: string): void {
  const temporaryFile = temporaryFileBeside(file);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(temporaryFile, content);
  renameSync(temporaryFile, file);
}

/** `undefined` when the file does not exist. */
export function readFileUnlessMissing(file: string): Promise<string | undefined> {
  return unlessMissing(readFile(file, "utf8"));
}

export function readFileUnlessMissingSync(file: string): string | undefined {
  try {
    return readFileSync(file, "utf8");
  } catch (error) {
    if (isMissingPathError(error)) return undefined;
    throw error;
  }
}

/** What `access` to a path answers; `undefined` when the path does not exist. */
export async function unlessMissing<Result>(access: Promise<Result>): Promise<Result | undefined> {
  try {
    return await access;
  } catch (error) {
    if (isMissingPathError(error)) return undefined;
    throw error;
  }
}

function temporaryFileBeside(file: string): string {
  return `${file}.${randomUUID()}.tmp`;
}

function isMissingPathError(error: unknown): boolean {
  const { code } = error as NodeJS.ErrnoException;
  return code === "ENOENT" || code === "ENOTDIR";
}

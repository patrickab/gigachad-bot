// File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files.
// - A write by rename puts the content into a uniquely named file beside the target and renames it over, so a reader
//   (another process too) sees the old file or the new one whole, never half of one; the parent directory is created
// - A read unless missing answers `undefined` for a file that does not exist (`ENOENT` only); every other error throws
// - Whether a file changed since it was read is told by its inode, size and mtime (`FileStats`), for the readers that
//   keep what they read of a session file and read on from there: the catalogue and `service/sessionFiles.ts`
// - Pi's session files and the service's event log are JSONL: each complete line ends in `NEWLINE`
// Used by the service's stores (writer lock, event log, lifecycle, sessions, tool hooks), marks, the catalogue and the
// readers of session files (`service/sessionFiles.ts`, live sessions, search).
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { mkdir, open, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

/** The byte ending each line of a JSONL file. */
export const NEWLINE = 0x0a;

/** What tells whether a file changed since it was read. */
export type FileStats = { inode: string; size: number; modifiedNanoseconds: string };

/** The stats of the file at `path`; `null` when there is none. */
export async function fileStats(path: string): Promise<FileStats | null> {
  try {
    const stats = await stat(path, { bigint: true });
    if (!stats.isFile()) return null;
    return { inode: stats.ino.toString(), size: Number(stats.size), modifiedNanoseconds: stats.mtimeNs.toString() };
  } catch (error) {
    if (isMissingPathError(error)) return null;
    throw error;
  }
}

export function isUnchanged(previous: FileStats, current: FileStats): boolean {
  return (
    previous.inode === current.inode &&
    previous.size === current.size &&
    previous.modifiedNanoseconds === current.modifiedNanoseconds
  );
}

/** Whether the same file is larger now, as an append leaves it; a rewrite in place can too. */
export function hasGrown(previous: FileStats, current: FileStats): boolean {
  return previous.inode === current.inode && current.size > previous.size;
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

export async function writeFileByRename(file: string, content: string): Promise<void> {
  const temporaryFile = temporaryFileBeside(file);
  await mkdir(dirname(file), { recursive: true });
  try {
    await writeFile(temporaryFile, content);
    await rename(temporaryFile, file);
  } catch (error) {
    await rm(temporaryFile, { force: true });
    throw error;
  }
}

/** As `writeFileByRename`, synchronously: the content is on disk when it returns. */
export function writeFileByRenameSync(file: string, content: string): void {
  const temporaryFile = temporaryFileBeside(file);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(temporaryFile, content);
  renameSync(temporaryFile, file);
}

/** The file's text; `undefined` when it does not exist. */
export async function readFileUnlessMissing(file: string): Promise<string | undefined> {
  try {
    return await readFile(file, "utf8");
  } catch (error) {
    if (isMissingFileError(error)) return undefined;
    throw error;
  }
}

/** As `readFileUnlessMissing`, synchronously. */
export function readFileUnlessMissingSync(file: string): string | undefined {
  try {
    return readFileSync(file, "utf8");
  } catch (error) {
    if (isMissingFileError(error)) return undefined;
    throw error;
  }
}

function temporaryFileBeside(file: string): string {
  return `${file}.${randomUUID()}.tmp`;
}

/** Whether a path does not exist, also because a part of it is no directory. */
export function isMissingPathError(error: unknown): boolean {
  const { code } = error as NodeJS.ErrnoException;
  return code === "ENOENT" || code === "ENOTDIR";
}

function isMissingFileError(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === "ENOENT";
}

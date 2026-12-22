// File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files.
// - A write by rename puts the content into a uniquely named file beside the target and renames it over, so a reader
//   (another process too) sees the old file or the new one whole, never half of one; the parent directory is created
// - A read unless missing answers `undefined` for a file that does not exist (`ENOENT` only); every other error throws
// - Pi's session files and the service's event log are JSONL: each complete line ends in `NEWLINE`
// Used by the service's stores (writer lock, event log, lifecycle, sessions, tool hooks), marks, catalogue and search.
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

/** The byte ending each line of a JSONL file. */
export const NEWLINE = 0x0a;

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

function isMissingFileError(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === "ENOENT";
}

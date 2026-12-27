/**
 * Records which files a piece of work reads, so that its result can be kept until one of them changes.
 *
 * Whoever opens a file or lists a directory a kept result may depend on calls `recordFileRead` first.
 */
import { AsyncLocalStorage } from "node:async_hooks";
import { lstatSync } from "node:fs";
import { isMissingFileError } from "./module-map/module-lines.ts";

/** Twice the longest tick of the Linux kernel, by which it advances the times of files. */
export const FILE_TIME_STEP_MS = 20;

export interface FileReads {
  /** Equal for two readings of the same files as long as none of them changed. */
  fingerprint: string;
  /** False when a file changed right before or during the work: a further change may then leave `fingerprint` equal. */
  isSettled: boolean;
  isUnchanged(): boolean;
}

/** A file as it was right before it was read. */
interface FileStamp {
  text: string;
  /** 0 for a missing file. */
  changedAtMs: number;
}

const currentStamps = new AsyncLocalStorage<Map<string, FileStamp>>();

/** Note that the file or directory at `path` (absolute, may be missing) is about to be read; does nothing outside `recordingFileReads`. */
export function recordFileRead(path: string): void {
  const stamps = currentStamps.getStore();
  if (stamps === undefined || stamps.has(path)) return;
  stamps.set(path, stampOf(path));
}

/** The result of `work` with the files it read. */
export async function recordingFileReads<T>(work: () => Promise<T>): Promise<{ result: T; reads: FileReads }> {
  const settledBeforeMs = Date.now() - FILE_TIME_STEP_MS;
  const stamps = new Map<string, FileStamp>();
  const result = await currentStamps.run(stamps, work);
  const reads: FileReads = {
    fingerprint: [...stamps].map(([path, { text }]) => `${path} ${text}\n`).sort().join(""),
    isSettled: [...stamps.values()].every(({ changedAtMs }) => changedAtMs < settledBeforeMs),
    isUnchanged: () => [...stamps].every(([path, { text }]) => stampOf(path).text === text),
  };
  return { result, reads };
}

function stampOf(path: string): FileStamp {
  try {
    const { ino, size, mtimeMs, ctimeMs } = lstatSync(path);
    return { text: `${ino} ${size} ${mtimeMs} ${ctimeMs}`, changedAtMs: ctimeMs };
  } catch (error) {
    if (isMissingFileError(error)) return { text: "missing", changedAtMs: 0 };
    throw error;
  }
}

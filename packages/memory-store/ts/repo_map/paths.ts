/**
 * Repository-relative POSIX paths: the directories a path lies in or below, and an order that ignores the locale.
 * Needs no Node or Bun at run time, so browser code can use it.
 */
import type { DirectoryPath } from "./types.ts";

export const ROOT_DIRECTORY: DirectoryPath = "";

/** `a/b.ts` -> `a`, `b.ts` -> `""`; for a path without a trailing slash. */
export function parentDirectoryOf(path: string): DirectoryPath {
  return path.split("/").slice(0, -1).join("/");
}

/** Whether `path` lies below `directory`: the root holds every path, no directory is below itself. */
export function isBelow(directory: DirectoryPath, path: string): boolean {
  if (directory === ROOT_DIRECTORY) return path !== ROOT_DIRECTORY;
  return path.startsWith(`${directory}/`);
}

/** `a/b/c.py` -> `.`, `a`, `a/b`. */
export function directoriesAbove(path: string): string[] {
  const directorySegments = path.split("/").slice(0, -1);
  return [".", ...directorySegments.map((_segment, depth) => directorySegments.slice(0, depth + 1).join("/"))];
}

/** Orders two strings by their code units: -1, 0 or 1. */
export function compareCodeUnits(left: string, right: string): number {
  if (left === right) return 0;
  return left < right ? -1 : 1;
}

/**
 * Short IDs for directories: the start of the sha256 of a directory's path, one length for all directories of a tree.
 * IDs hold for the set of directories they were computed from, so they are never stored.
 */
import { createHash } from "node:crypto";
import type { DirectoryPath } from "./types.ts";

const hashOf = (directory: DirectoryPath): string => createHash("sha256").update(directory).digest("hex");

/** Each directory with its ID, at the shortest length at which all IDs are unique. */
export function folderIdsOf(directories: Iterable<DirectoryPath>): Map<DirectoryPath, string> {
  const hashes = new Map([...directories].map((directory) => [directory, hashOf(directory)]));
  let length = 1;
  while (new Set([...hashes.values()].map((hash) => hash.slice(0, length))).size < hashes.size) length++;
  return new Map([...hashes].map(([directory, hash]) => [directory, hash.slice(0, length)]));
}

/** Every one of `directories` whose sha256 starts with `id`. */
export function directoriesWithId(directories: Iterable<DirectoryPath>, id: string): DirectoryPath[] {
  return [...directories].filter((directory) => hashOf(directory).startsWith(id));
}

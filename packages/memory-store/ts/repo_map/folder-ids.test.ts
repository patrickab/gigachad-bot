/** Tests of the short directory IDs and of leading an ID back to its directories. */
import { createHash } from "node:crypto";
import { describe, expect, test } from "bun:test";
import { directoriesWithId, folderIdsOf } from "./folder-ids.ts";

const SHARED_PREFIX_LENGTH = 5;

const hashOf = (path: string): string => createHash("sha256").update(path).digest("hex");

/** Two paths whose hashes start alike for at least `SHARED_PREFIX_LENGTH` characters. */
function findPathsSharingHashPrefix(): [string, string] {
  const pathsByPrefix = new Map<string, string>();
  for (let index = 0; ; index++) {
    const path = `src/folder-${index}`;
    const prefix = hashOf(path).slice(0, SHARED_PREFIX_LENGTH);
    const earlierPath = pathsByPrefix.get(prefix);
    if (earlierPath !== undefined) return [earlierPath, path];
    pathsByPrefix.set(prefix, path);
  }
}

describe("folder IDs", () => {
  const [first, second] = findPathsSharingHashPrefix();
  const directories = ["", "src", first, second];
  const ids = folderIdsOf(directories);

  test("all have one length, the shortest at which they are unique", () => {
    const lengths = new Set([...ids.values()].map((id) => id.length));
    expect(lengths.size).toBe(1);
    const [length] = lengths;
    expect(length).toBeGreaterThan(SHARED_PREFIX_LENGTH);
    expect(new Set(ids.values()).size).toBe(directories.length);
    const shorterIds = directories.map((directory) => hashOf(directory).slice(0, length! - 1));
    expect(new Set(shorterIds).size).toBeLessThan(directories.length);
  });

  test("an ID leads back to its directory", () => {
    for (const [directory, id] of ids) expect(directoriesWithId(directories, id)).toEqual([directory]);
  });

  test("a shared prefix leads to all directories that have it", () => {
    const sharedPrefix = hashOf(first).slice(0, SHARED_PREFIX_LENGTH);
    expect(directoriesWithId(directories, sharedPrefix)).toEqual([first, second]);
  });

  test("an unknown ID leads to no directory", () => {
    expect(directoriesWithId(directories, "not-an-id")).toEqual([]);
  });

  test.each([[""], ["src/pi"]])("a single directory %p gets an ID that leads back to it", (directory) => {
    const id = folderIdsOf([directory]).get(directory)!;
    expect(id).toHaveLength(1);
    expect(directoriesWithId([directory], id)).toEqual([directory]);
  });
});

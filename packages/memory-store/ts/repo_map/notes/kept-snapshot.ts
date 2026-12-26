/**
 * The last snapshot of each repository, kept in memory and read again only when something it was read from changed.
 *
 * - The one rule when a repository's map has to be read again: a stat fingerprint (inode, size, mtime, ctime) of the git
 *   index and the ignore file (they decide the tree's file list), every tree file, every note log and the overview logs
 *   of the tree's directories. Whatever else `readRepository` comes to depend on has to be added, or the kept snapshot goes stale
 *   - What is stat'ed is named by its owner: ts/module-map/tree.ts, ts/notes/versions.ts, ts/pages/overviews.ts
 * - The fingerprint is taken before the read it covers, so a change during a read leads to another read
 * - Trap: a write within the file system's timestamp granularity that keeps the size, during a read, goes unseen
 * - Reads through `readRepository` of ts/notes/snapshot.ts; used by the viewer's reader in ts/visualize/graph.ts
 */
import { lstat, readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { isMissingFileError } from "../module-map/module-lines.ts";
import { IGNORE_FILE_NAME, readTree } from "../module-map/tree.ts";
import { overviewLogFiles } from "../pages/overviews.ts";
import { directoriesFrom } from "../pages/page.ts";
import { resolveStore, type KnownRepository, type ResolvedStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import { readRepository } from "./snapshot.ts";
import type { RepositorySnapshot } from "./types.ts";
import { noteLogFiles } from "./versions.ts";

const GIT_ENTRY = ".git";
const ROOT_DIRECTORY = "";

/** What a snapshot is read from besides the tree's file list, which follows from the git index and the ignore file. */
interface SnapshotSource {
  checkoutDir: string;
  store: ResolvedStore;
  treeFiles: string[];
  treeDirectories: DirectoryPath[];
}

export interface KeptSnapshot {
  snapshot: RepositorySnapshot;
  /** Equal as long as nothing the snapshot was read from changed. */
  fingerprint: string;
}

interface KeptRead extends KeptSnapshot {
  source: SnapshotSource;
}

export interface SnapshotKeeper {
  /** The snapshot of the repository as it is now: the kept one while it is unchanged, else a new read. */
  read(repository: KnownRepository): Promise<KeptSnapshot>;
  /** Drop what is kept of the repository named `name`. */
  forget(name: string): void;
}

/**
 * A keeper of the last snapshot of each repository read from its store under `root` (default memory-store's).
 *
 * - The check at each request takes about 10 ms at 5,700 files
 * - Concurrent requests share one pending read; a failed read is not kept
 */
export function createSnapshotKeeper(root?: string): SnapshotKeeper {
  const keptReads = new Map<string, Promise<KeptRead>>();

  function readAndKeep(repository: KnownRepository): Promise<KeptRead> {
    const read = readWithFingerprint(repository, root);
    keptReads.set(repository.name, read);
    read.catch(() => {
      if (keptReads.get(repository.name) === read) keptReads.delete(repository.name);
    });
    return read;
  }

  async function currentRead(repository: KnownRepository): Promise<KeptRead> {
    const kept = keptReads.get(repository.name);
    if (kept === undefined) return readAndKeep(repository);
    const keptRead = await kept.catch(() => null);
    const isReusable = keptRead !== null && keptRead.source.checkoutDir === repository.checkoutDir && (await isUnchanged(keptRead));
    if (isReusable) return keptRead;
    // Another request replaced the read meanwhile: share that one instead of reading once more
    if (keptReads.get(repository.name) !== kept) return currentRead(repository);
    return readAndKeep(repository);
  }

  return { read: currentRead, forget: (name) => void keptReads.delete(name) };
}

/** The snapshot of `repository` with its fingerprint; each part is stat'ed before what it covers is read. */
async function readWithFingerprint(repository: KnownRepository, root: string | undefined): Promise<KeptRead> {
  const { checkoutDir } = repository;
  const options = { store: repository.name, root };
  const treeListFingerprint = await treeListFingerprintOf(checkoutDir);
  const [tree, store] = await Promise.all([readTree(checkoutDir), resolveStore(checkoutDir, options)]);
  const treeFiles = tree.paths.filter((path) => !path.endsWith("/"));
  const source = { checkoutDir, store, treeFiles, treeDirectories: directoriesFrom(tree, ROOT_DIRECTORY) };
  const fingerprint = treeListFingerprint + (await contentFingerprintOf(source));
  return { source, fingerprint, snapshot: await readRepository(checkoutDir, options) };
}

async function isUnchanged({ source, fingerprint }: KeptRead): Promise<boolean> {
  const treeListFingerprint = await treeListFingerprintOf(source.checkoutDir);
  return treeListFingerprint + (await contentFingerprintOf(source)) === fingerprint;
}

/** What the module tree's file list is read from: the git index and the ignore file. */
async function treeListFingerprintOf(checkoutDir: string): Promise<string> {
  const gitDirectory = await gitDirectoryOf(checkoutDir);
  return statLinesOf([join(gitDirectory, "index"), join(checkoutDir, IGNORE_FILE_NAME)]);
}

/** The git directory of a checkout: `.git/`, or the one a linked worktree's `.git` file points to. */
async function gitDirectoryOf(checkoutDir: string): Promise<string> {
  const gitEntry = join(checkoutDir, GIT_ENTRY);
  let pointer: string;
  try {
    pointer = await readFile(gitEntry, "utf8");
  } catch (error) {
    // EISDIR: a primary checkout, `.git` is the directory; a missing one is reported by the index stat
    if (isMissingFileError(error) || (error as NodeJS.ErrnoException).code === "EISDIR") return gitEntry;
    throw error;
  }
  const gitDirectory = /^gitdir: (.+)$/m.exec(pointer)?.[1];
  return gitDirectory === undefined ? gitEntry : resolve(checkoutDir, gitDirectory.trim());
}

/** The tree's files on disk and the logs of notes and overviews. */
async function contentFingerprintOf({ checkoutDir, store, treeFiles, treeDirectories }: SnapshotSource): Promise<string> {
  const treeFilePaths = treeFiles.map((path) => join(checkoutDir, path));
  const noteLogs = await noteLogFiles(store);
  return statLinesOf([...treeFilePaths, ...noteLogs, ...overviewLogFiles(store, treeDirectories)]);
}

/** One line per path: its identity, size and times, or "missing". */
async function statLinesOf(paths: readonly string[]): Promise<string> {
  const lines = await Promise.all(
    paths.map(async (path) => {
      try {
        const { ino, size, mtimeMs, ctimeMs } = await lstat(path);
        return `${path} ${ino} ${size} ${mtimeMs} ${ctimeMs}\n`;
      } catch (error) {
        if (isMissingFileError(error)) return `${path} missing\n`;
        throw error;
      }
    }),
  );
  return lines.join("");
}

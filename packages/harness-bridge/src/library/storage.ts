// The library's files on disk: the index of everything ever installed and the copied content. Internal to `library.ts`.
// - `index.json` is the only truth about what is installed: replaced whole by rename, so a reader needs no lock
// - `content/<uuid>/` holds what one install copied. Once the index names it, it is never changed, moved or deleted:
//   threads fixed to a version read it by this path. A change that fails removes the folders it copied
// - `library.lock` is an SQLite file only for its lock, which the operating system frees when its holder dies
// - A missing index is an empty library; one that cannot be read or parsed is `unavailable`, never empty
// Works with `library.ts`, which decides what an install, an update and a removal record here.
import { randomUUID } from "node:crypto";
import { cp, mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { basename, join } from "node:path";
import type { AgentId, GeneralAgent } from "../agents/types";
import type { Connector } from "../connectors/connector";
import { EngineError } from "../contract";
import { isPlainObject, parsedJson } from "../values";
import type { LibraryItemKind, LibraryOrigin } from "./types";

const INDEX_FILE = "index.json";
const LOCK_FILE = "library.lock";
const CONTENT_FOLDER = "content";
const INDEX_FORMAT = 1;
const LOCK_WAIT_MS = 60_000;
const LOCK_RETRY_MS = 20;

/** `sourceName`: its name in the installed content, `name` the one it got here. `version`: what a `LayerRef` gives. */
export type HeldSkill = { sourceName: string; name: string; version: string; path: string };

/** As `HeldSkill`; the name it got here is the connector's. */
export type HeldConnector = { sourceName: string; version: string; connector: Connector };

/** What one install recorded: a skill or connector item holds exactly itself, an agent what its bundle brought. */
export type InstalledVersion = {
  version: string;
  origin: LibraryOrigin;
  description: string;
  /** Null for a skill or connector. */
  agent: GeneralAgent | null;
  skills: HeldSkill[];
  connectors: HeldConnector[];
  unapplied: { field: string; text: string }[];
};

export type InstalledItem = {
  id: string;
  kind: LibraryItemKind;
  name: string;
  /** Null for a skill or connector. */
  agentId: AgentId | null;
  isRemoved: boolean;
  /** Oldest first, never empty; the last is the current one. */
  versions: InstalledVersion[];
};

/** `items`: in the order of their latest install. */
export type LibraryIndex = { format: typeof INDEX_FORMAT; items: InstalledItem[] };

/** Copies a file or folder into the library and answers its lasting path. */
export type CopyContent = (path: string) => Promise<string>;

/** Answers the index to record (the given one: nothing changed) and the result of the whole change. */
export type IndexChange<Result> = (
  index: LibraryIndex,
  copyContent: CopyContent,
) => Promise<{ index: LibraryIndex; result: Result }>;

export type LibraryStorage = {
  readIndex(): Promise<LibraryIndex>;
  /** Runs `change` alone among all processes. When it or the record of its index fails, nothing of it stays. */
  changeIndex<Result>(change: IndexChange<Result>): Promise<Result>;
};

export function libraryStorage(directory: string): LibraryStorage {
  const indexFile = join(directory, INDEX_FILE);

  async function changeLocked<Result>(change: IndexChange<Result>): Promise<Result> {
    const copiedFolders: string[] = [];
    const copyContent: CopyContent = async (path) => {
      const folder = join(directory, CONTENT_FOLDER, randomUUID());
      copiedFolders.push(folder);
      await orUnavailable(`${path} cannot be copied into the library`, () => copyInto(folder, path));
      return join(folder, basename(path));
    };

    try {
      const before = await readIndex(indexFile);
      const { index, result } = await change(before, copyContent);
      if (index !== before) {
        await orUnavailable("The library's index cannot be written", () => replaceFile(indexFile, JSON.stringify(index)));
      }
      return result;
    } catch (error) {
      await Promise.all(copiedFolders.map((folder) => rm(folder, { recursive: true, force: true })));
      throw error;
    }
  }

  return {
    readIndex: () => readIndex(indexFile),
    async changeIndex(change) {
      const release = await orUnavailable(`The library ${directory} cannot be changed`, () => takeLock(directory));
      try {
        return await changeLocked(change);
      } finally {
        release();
      }
    },
  };
}

async function readIndex(indexFile: string): Promise<LibraryIndex> {
  const text = await orUnavailable("The library's index cannot be read", () => readUnlessMissing(indexFile));
  if (text === null) return { format: INDEX_FORMAT, items: [] };

  const index: unknown = parsedJson(text);
  const isIndex = isPlainObject(index) && index.format === INDEX_FORMAT && Array.isArray(index.items);
  if (!isIndex) throw new EngineError("unavailable", `${indexFile} is no library index of format ${INDEX_FORMAT}`);
  return index as LibraryIndex;
}

async function readUnlessMissing(file: string): Promise<string | null> {
  try {
    return await readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}

/** Links become what they point to: one written as an absolute path would lead back to the caller's download. */
async function copyInto(folder: string, path: string): Promise<void> {
  await mkdir(folder, { recursive: true });
  await cp(path, join(folder, basename(path)), { recursive: true, dereference: true });
}

/** Synced before the rename, so a power failure leaves the old file or the new one, never an empty one. */
async function replaceFile(file: string, content: string): Promise<void> {
  const temporaryFile = `${file}.${randomUUID()}.tmp`;
  try {
    const handle = await open(temporaryFile, "w");
    try {
      await handle.writeFile(content);
      await handle.sync();
    } finally {
      await handle.close();
    }
    await rename(temporaryFile, file);
  } catch (error) {
    await rm(temporaryFile, { force: true });
    throw error;
  }
}

/** Waits until no other caller, of this or another process, holds the lock; answers its release. */
async function takeLock(directory: string): Promise<() => void> {
  await mkdir(directory, { recursive: true });
  // Loaded here, as the package entry must stay loadable by programs that do not run on Bun.
  const { Database } = await import("bun:sqlite");
  const lock = new Database(join(directory, LOCK_FILE));
  const deadline = Date.now() + LOCK_WAIT_MS;
  try {
    while (!isTransactionTaken(lock)) {
      if (Date.now() > deadline) throw new Error(`another change holds it for more than ${LOCK_WAIT_MS / 1000} s`);
      await new Promise((resolve) => setTimeout(resolve, LOCK_RETRY_MS));
    }
    return () => lock.close();
  } catch (error) {
    lock.close();
    throw error;
  }
}

/** Whether `lock` got the file's one exclusive transaction, which lasts until it is closed. */
function isTransactionTaken(lock: { run(statement: string): unknown }): boolean {
  try {
    lock.run("BEGIN EXCLUSIVE");
    return true;
  } catch (error) {
    if ((error as { code?: string }).code === "SQLITE_BUSY") return false;
    throw error;
  }
}

async function orUnavailable<Result>(problem: string, act: () => Promise<Result>): Promise<Result> {
  try {
    return await act();
  } catch (error) {
    throw new EngineError("unavailable", `${problem}: ${(error as Error).message}`);
  }
}

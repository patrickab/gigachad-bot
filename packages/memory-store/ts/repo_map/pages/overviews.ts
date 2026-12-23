/**
 * The stored versions of overviews: one add-only memory-store Log per directory, `overviews/<directory>.jsonl`
 * under the resolved store (the root: `overviews/.root.jsonl`), a version per added item.
 *
 * - A legacy store may also hold `overviews.jsonl` (record `overview` with a `directory` field), written by the pinned
 *   factory: read-only history, never appended to or rewritten. A directory's history is its legacy versions, then its
 *   own log's; so its latest is its own log's last, else its last legacy version
 * - A version stores `text` always (free prose, or the rendering of its parts made at the write, never re-rendered at a
 *   read: parents digest it) and `parts` as JSON or null; a line stored before `parts` existed reads as null
 * - The two records have different names, so a new id (`directory-overview-<n>`) never equals a legacy id (`overview-<n>`)
 * - A read opens the logs of the directories asked for and the legacy log once, never every log of the store
 * - Every read goes through `readStoreLog`: a malformed log fails the read and the append, and is never rewritten
 *   - An append reads the directory's own log before `appendWith`: `appendWith` reads strictly before its callback,
 *     so a damaged log would otherwise surface as memory-store's `corrupt` instead of `store_malformed`
 * - An append compares `base` with the latest version under the directory log's own lock (`appendWith`), so of
 *   concurrent appends on the same base exactly one is stored; the store is prepared by `prepareStoreForAppend`
 * - Consumes memory-store (`Log`), ts/store.ts and the shapes of ts/types.ts; knows nothing of git
 * - Provides `latestOverviews` and `appendOverview` to ts/pages/page.ts and ts/notes/snapshot.ts, `Baseline` to ts/pages/staleness.ts
 */
import { join } from "node:path";
import { Log, json, line, record, text, type Action, type Item } from "../../plugin-kit.ts";
import { prepareStoreForAppend, readStoreLog, type ResolvedStore } from "../store.ts";
import { RepoMapError, type Author, type DirectoryPath, type OverviewParts, type OverviewVersion } from "../types.ts";

/** What an overview was written against: each part of its directory with a digest of that part's description. */
export interface Baseline {
  /** Own file path -> digest of its header comment; null without header. */
  files: Record<string, string | null>;
  /** Child directory path -> digest of its overview text; null without overview. */
  children: Record<DirectoryPath, string | null>;
}

export interface StoredOverview {
  directory: DirectoryPath;
  version: OverviewVersion;
  /** The free prose, or the rendering of `parts` made at the write. */
  text: string;
  /** The structured parts; null for a free-prose version, a line stored before parts existed and every legacy version. */
  parts: OverviewParts | null;
  /** Of this version. */
  author: Author;
  /** ISO 8601 UTC, of this version. */
  time: string;
  baseline: Baseline;
}

export interface OverviewAppend {
  directory: DirectoryPath;
  /** The version the writer read; null = none existed. */
  base: OverviewVersion | null;
  author: Author;
  /** Omitted = keep the latest version's text and parts. */
  text?: string;
  /** The parts `text` renders; only with `text`, omitted = free prose. */
  parts?: OverviewParts;
  baseline: Baseline;
}

export type AppendResult = { ok: true; stored: StoredOverview } | { ok: false; current: StoredOverview };

const OVERVIEWS_DIRECTORY = "overviews";
const ROOT_LOG_NAME = ".root";
const LOG_EXTENSION = ".jsonl";
const LEGACY_LOG_FILE = "overviews.jsonl";
const ROOT_DIRECTORY = "";

const versionFields = {
  text: text(),
  author_role: line(),
  author_id: line(),
  /** The Baseline as JSON. */
  baseline: text(),
};

const directoryOverviewVersion = record("directory-overview", {
  describe: "One version of the overview of the directory the log belongs to",
  fields: { ...versionFields, parts: json<OverviewParts>({ nullable: true }) },
});

const legacyOverviewVersion = record("overview", {
  describe: "One version of the overview of a directory",
  fields: { directory: line(), ...versionFields },
});

type OverviewItem = Item<typeof directoryOverviewVersion.fields>;
type LegacyOverviewItem = Item<typeof legacyOverviewVersion.fields>;
/** A version of either log; `parts` is absent from legacy versions and from lines stored before parts existed. */
type VersionItem = Item<typeof versionFields> & { parts?: OverviewParts | null };

function directoryLog(store: ResolvedStore, directory: DirectoryPath): Log<typeof directoryOverviewVersion.fields> {
  const logName = directory === ROOT_DIRECTORY ? ROOT_LOG_NAME : directory;
  return new Log(directoryOverviewVersion, join(store.directory, OVERVIEWS_DIRECTORY, `${logName}${LOG_EXTENSION}`), {});
}

const legacyLog = (store: ResolvedStore): Log<typeof legacyOverviewVersion.fields> =>
  new Log(legacyOverviewVersion, join(store.directory, LEGACY_LOG_FILE), {});

function storedOverview(directory: DirectoryPath, item: VersionItem): StoredOverview {
  return {
    directory,
    version: item.id,
    text: item.text,
    parts: item.parts ?? null,
    author: { role: item.author_role, id: item.author_id },
    time: item.at,
    baseline: JSON.parse(item.baseline) as Baseline,
  };
}

const lastBySeq = <T extends { seq: number }>(items: T[]): T | undefined =>
  items.sort((first, second) => first.seq - second.seq).at(-1);

/** The last legacy version of each directory that has one; empty without a legacy log. */
async function latestLegacyItems(store: ResolvedStore): Promise<Map<DirectoryPath, LegacyOverviewItem>> {
  const items = await readStoreLog(legacyLog(store));
  const itemsBySeq = items.sort((first, second) => first.seq - second.seq);
  return new Map(itemsBySeq.map((item) => [item.directory, item] as const));
}

/** The latest version of `directory`: its own log's last, else `legacyItem`. */
async function latestOverviewOf(
  store: ResolvedStore,
  directory: DirectoryPath,
  legacyItem: LegacyOverviewItem | undefined,
): Promise<StoredOverview | undefined> {
  const ownItem = lastBySeq(await readStoreLog(directoryLog(store, directory)));
  const latestItem = ownItem ?? legacyItem;
  return latestItem === undefined ? undefined : storedOverview(directory, latestItem);
}

/** The latest version of each of `directories` that has one; creates nothing. */
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>> {
  const legacyItems = await latestLegacyItems(store);
  const latest = new Map<DirectoryPath, StoredOverview>();
  // One log after the other: a large tree must not open every log at once.
  for (const directory of directories) {
    const overview = await latestOverviewOf(store, directory, legacyItems.get(directory));
    if (overview !== undefined) latest.set(directory, overview);
  }
  return latest;
}

/** Throws `no_overview` when `next` confirms or names a base while the directory has no version. */
function checkAppendable(current: StoredOverview | undefined, next: OverviewAppend): void {
  if (current !== undefined) return;
  if (next.text === undefined) {
    throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to confirm`);
  }
  if (next.base !== null) {
    throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to base on (base ${next.base})`);
  }
}

/** The item a single `add` of `appendWith` stands for. */
const itemOf = (action: Action): OverviewItem =>
  ({ ...action.data, id: action.id, seq: action.seq, at: action.at, by: action.by }) as OverviewItem;

/** Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that latest version and writes nothing. */
export async function appendOverview(store: ResolvedStore, next: OverviewAppend): Promise<AppendResult> {
  const log = directoryLog(store, next.directory);
  // A checked read first: a malformed log fails before anything is written.
  await readStoreLog(log);
  await prepareStoreForAppend(store);
  let current: StoredOverview | undefined;
  const appended = await log.appendWith(async () => {
    current = (await latestOverviews(store, [next.directory])).get(next.directory);
    checkAppendable(current, next);
    if (current !== undefined && current.version !== next.base) return null;
    const isConfirm = next.text === undefined;
    const data = {
      text: isConfirm ? (current as StoredOverview).text : next.text,
      parts: isConfirm ? (current as StoredOverview).parts : (next.parts ?? null),
      author_role: next.author.role,
      author_id: next.author.id,
      baseline: JSON.stringify(next.baseline),
    };
    return [{ op: "add", data }];
  }, `${next.author.role}:${next.author.id}`);

  if (appended === null) return { ok: false, current: current as StoredOverview };
  return { ok: true, stored: storedOverview(next.directory, itemOf(appended[0] as Action)) };
}

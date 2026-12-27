/**
 * The stored versions of directory overviews: reads them, chooses the one that fits a tree and appends new ones.
 * A damaged log is refused with `store_malformed` and left as it is.
 */
import { join } from "node:path";
import { Log, json, line, record, text, type Action, type Item } from "../../plugin-kit.ts";
import { appendToStoreLog, readStoreLog, type ResolvedStore } from "../store.ts";
import { RepoMapError, type Author, type DirectoryPath, type OverviewParts, type OverviewVersion } from "../types.ts";
import { staleReasons } from "./staleness.ts";

/** The state of a directory an overview was written against. */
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
  /** Null for free prose. */
  parts: OverviewParts | null;
  author: Author;
  /** ISO 8601 UTC. */
  time: string;
  baseline: Baseline;
}

/** A version to append, without what it says. */
export interface VersionAppend {
  directory: DirectoryPath;
  /** The version the writer read in the tree `baseline` is of; null = none existed. */
  base: OverviewVersion | null;
  author: Author;
  baseline: Baseline;
}

export interface OverviewAppend extends VersionAppend {
  text: string;
  /** The parts `text` renders; omitted = free prose. */
  parts?: OverviewParts;
}

/** `current`: the version chosen for the writer's baseline, which is not the base; nothing was stored. */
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
  baseline: text(),
};

// The two records keep different names, so an id of one log never equals an id of the other
const directoryOverviewVersion = record("directory-overview", {
  describe: "One version of the overview of the directory the log belongs to",
  fields: { ...versionFields, parts: json<OverviewParts>({ nullable: true }) },
});

const legacyOverviewVersion = record("overview", {
  describe: "One version of the overview of a directory",
  fields: { directory: line(), ...versionFields },
});

type OverviewItem = Item<typeof directoryOverviewVersion.fields>;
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

const inOrderStored = <T extends { seq: number }>(items: readonly T[]): T[] =>
  [...items].sort((first, second) => first.seq - second.seq);

/** The absolute path of every log `overviewVersions` reads for `directories`, whether it exists or not. */
export function overviewLogFiles(store: ResolvedStore, directories: readonly DirectoryPath[]): string[] {
  return [legacyLog(store).file, ...directories.map((directory) => directoryLog(store, directory).file)];
}

/** Every version of each of `directories` that has one, oldest first; creates nothing. */
export async function overviewVersions(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview[]>> {
  const legacyItems = inOrderStored(await readStoreLog(legacyLog(store)));
  const legacyItemsByDirectory = Map.groupBy(legacyItems, (item) => item.directory);
  const versionsByDirectory = new Map<DirectoryPath, StoredOverview[]>();
  // One log after the other: a large tree must not open every log at once.
  for (const directory of directories) {
    const ownItems = inOrderStored(await readStoreLog(directoryLog(store, directory)));
    const items: VersionItem[] = [...(legacyItemsByDirectory.get(directory) ?? []), ...ownItems];
    if (items.length > 0) versionsByDirectory.set(directory, items.map((item) => storedOverview(directory, item)));
  }
  return versionsByDirectory;
}

/** Of a directory's `versions` (oldest first) the newest that is current for `baseline`, else the newest. */
export function versionForBaseline(versions: readonly StoredOverview[], baseline: Baseline): StoredOverview | undefined {
  const newestCurrent = versions.findLast((version) => staleReasons(version.baseline, baseline).length === 0);
  return newestCurrent ?? versions.at(-1);
}

/** The latest version of each of `directories` that has one, whatever tree it was written for. */
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>> {
  const versionsByDirectory = await overviewVersions(store, directories);
  return new Map([...versionsByDirectory].map(([directory, versions]) => [directory, versions.at(-1)!] as const));
}

/** The item a single appended `add` stands for. */
const itemOf = (action: Action): OverviewItem =>
  ({ ...action.data, id: action.id, seq: action.seq, at: action.at, by: action.by }) as OverviewItem;

/** Append a version with a new text; throws `no_overview` for a base in a directory without any version. */
export function appendOverview(store: ResolvedStore, { text, parts, ...next }: OverviewAppend): Promise<AppendResult> {
  return appendVersion(store, next, (current) => {
    if (current === undefined && next.base !== null) {
      throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to base on (base ${next.base})`);
    }
    return { text, parts: parts ?? null };
  });
}

/** Append a version that says what its base says; throws `no_overview` in a directory without any version. */
export function appendConfirm(store: ResolvedStore, next: VersionAppend): Promise<AppendResult> {
  return appendVersion(store, next, (current) => {
    if (current === undefined) {
      throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to confirm`);
    }
    return current;
  });
}

/** Append `next` with the content `contentOn` answers for the version now chosen for its baseline, if that is its base. */
async function appendVersion(
  store: ResolvedStore,
  next: VersionAppend,
  contentOn: (current: StoredOverview | undefined) => Pick<StoredOverview, "text" | "parts">,
): Promise<AppendResult> {
  const log = directoryLog(store, next.directory);
  let current: StoredOverview | undefined;
  const appended = await appendToStoreLog(store, log, async () => {
    const versions = (await overviewVersions(store, [next.directory])).get(next.directory) ?? [];
    current = versionForBaseline(versions, next.baseline);
    const { text, parts } = contentOn(current);
    if (current !== undefined && current.version !== next.base) return null;
    const data = {
      text,
      parts,
      author_role: next.author.role,
      author_id: next.author.id,
      baseline: JSON.stringify(next.baseline),
    };
    return [{ op: "add", data }];
  }, `${next.author.role}:${next.author.id}`);

  if (appended === null) return { ok: false, current: current as StoredOverview };
  return { ok: true, stored: storedOverview(next.directory, itemOf(appended[0] as Action)) };
}

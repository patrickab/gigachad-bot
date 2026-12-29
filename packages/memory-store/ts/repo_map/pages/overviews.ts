/**
 * The stored versions of directory overviews: reads them, chooses the one closest to a tree and appends new ones, unless
 * the writer's base is unknown or another version fits its tree. A damaged log is refused with `store_malformed` and kept.
 */
import { join } from "node:path";
import { Log, json, line, record, text, type Action, type Item } from "../../plugin-kit.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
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
  /** The rendering of `parts` made at the write. */
  text: string;
  parts: OverviewParts;
  author: Author;
  /** ISO 8601 UTC. */
  time: string;
  baseline: Baseline;
}

/** A version to append, without what it says. */
export interface VersionAppend {
  directory: DirectoryPath;
  /** The version the writer read; null = none existed. */
  base: OverviewVersion | null;
  author: Author;
  baseline: Baseline;
}

export interface OverviewAppend extends VersionAppend {
  /** The rendering of `parts`. */
  text: string;
  parts: OverviewParts;
}

/** `current`: the version chosen for the writer's baseline; nothing was stored. */
export type AppendResult = { ok: true; stored: StoredOverview } | { ok: false; current: StoredOverview };

const OVERVIEWS_DIRECTORY = "overviews";
const ROOT_LOG_NAME = ".root";
const LOG_EXTENSION = ".jsonl";

const directoryOverviewVersion = record("directory-overview", {
  describe: "One version of the overview of the directory the log belongs to",
  fields: { text: text(), author_role: line(), author_id: line(), baseline: text(), parts: json<OverviewParts>() },
});

type OverviewItem = Item<typeof directoryOverviewVersion.fields>;

function directoryLog(store: ResolvedStore, directory: DirectoryPath): Log<typeof directoryOverviewVersion.fields> {
  const logName = directory === ROOT_DIRECTORY ? ROOT_LOG_NAME : directory;
  return new Log(directoryOverviewVersion, join(store.directory, OVERVIEWS_DIRECTORY, `${logName}${LOG_EXTENSION}`), {});
}

function storedOverview(directory: DirectoryPath, item: OverviewItem): StoredOverview {
  return {
    directory,
    version: item.id,
    text: item.text,
    parts: item.parts,
    author: { role: item.author_role, id: item.author_id },
    time: item.at,
    baseline: JSON.parse(item.baseline) as Baseline,
  };
}

const inOrderStored = <T extends { seq: number }>(items: readonly T[]): T[] =>
  [...items].sort((first, second) => first.seq - second.seq);

/** Every version of each of `directories` that has one, oldest first; creates nothing. */
export async function overviewVersions(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview[]>> {
  const versionsByDirectory = new Map<DirectoryPath, StoredOverview[]>();
  // One log after the other: a large tree must not open every log at once.
  for (const directory of directories) {
    const items = inOrderStored(await readStoreLog(directoryLog(store, directory)));
    if (items.length > 0) versionsByDirectory.set(directory, items.map((item) => storedOverview(directory, item)));
  }
  return versionsByDirectory;
}

interface ClosestVersion {
  version: StoredOverview;
  staleReasonCount: number;
}

/** Of `versions` (oldest first) the one with the fewest stale reasons against `baseline`, the newest of those on a tie. */
function closestVersion(versions: readonly StoredOverview[], baseline: Baseline): ClosestVersion | undefined {
  let closest: ClosestVersion | undefined;
  // Newest first, so a tie keeps the newer version and a version that fits ends the search
  for (let index = versions.length - 1; index >= 0 && closest?.staleReasonCount !== 0; index--) {
    const version = versions[index] as StoredOverview;
    const staleReasonCount = staleReasons(version.baseline, baseline).length;
    if (closest === undefined || staleReasonCount < closest.staleReasonCount) closest = { version, staleReasonCount };
  }
  return closest;
}

/** The version of a directory's `versions` (oldest first) that a tree with `baseline` shows. */
export function versionForBaseline(versions: readonly StoredOverview[], baseline: Baseline): StoredOverview | undefined {
  return closestVersion(versions, baseline)?.version;
}

/** The item a single appended `add` stands for. */
const itemOf = (action: Action): OverviewItem =>
  ({ ...action.data, id: action.id, seq: action.seq, at: action.at, by: action.by }) as OverviewItem;

/** Append a version with new parts; throws `no_overview` for a base in a directory without any version. */
export function appendOverview(store: ResolvedStore, { text, parts, ...next }: OverviewAppend): Promise<AppendResult> {
  return appendVersion(store, next, (versions) => {
    if (versions.length === 0 && next.base !== null) {
      throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to base on (base ${next.base})`);
    }
    return { text, parts };
  });
}

/** Append a version that says what its base says; throws `no_overview` in a directory without any version. */
export function appendConfirm(store: ResolvedStore, next: VersionAppend): Promise<AppendResult> {
  return appendVersion(store, next, (versions, baseVersion) => {
    if (versions.length === 0) {
      throw new RepoMapError("no_overview", `directory "${next.directory}" has no overview to confirm`);
    }
    return baseVersion;
  });
}

type Content = Pick<StoredOverview, "text" | "parts">;

/**
 * Append `next` with the content `contentOf` answers, unless its base names none of the directory's versions or another
 * version than the base fits its baseline.
 */
async function appendVersion(
  store: ResolvedStore,
  next: VersionAppend,
  contentOf: (versions: readonly StoredOverview[], baseVersion: StoredOverview | undefined) => Content | undefined,
): Promise<AppendResult> {
  const log = directoryLog(store, next.directory);
  let current: StoredOverview | undefined;
  const appended = await appendToStoreLog(store, log, async () => {
    const versions = (await overviewVersions(store, [next.directory])).get(next.directory) ?? [];
    const closest = closestVersion(versions, next.baseline);
    current = closest?.version;
    const baseVersion = versions.find((version) => version.version === next.base);
    const content = contentOf(versions, baseVersion);
    const isBaseUnknown = versions.length > 0 && baseVersion === undefined;
    const isAnotherVersionFitting = closest?.staleReasonCount === 0 && closest.version.version !== next.base;
    if (content === undefined || isBaseUnknown || isAnotherVersionFitting) return null;
    const data = {
      text: content.text,
      parts: content.parts,
      author_role: next.author.role,
      author_id: next.author.id,
      baseline: JSON.stringify(next.baseline),
    };
    return [{ op: "add", data }];
  }, `${next.author.role}:${next.author.id}`);

  if (appended === null) return { ok: false, current: current as StoredOverview };
  return { ok: true, stored: storedOverview(next.directory, itemOf(appended[0] as Action)) };
}

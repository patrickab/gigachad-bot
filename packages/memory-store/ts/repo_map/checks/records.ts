/**
 * What the map's store remembers about checks of its pages: the memory-store Log `checks.jsonl`, one item per checking scout.
 *
 * - An item is open from `recordStartedCheck` until `settleCheck` fills its `settlement` in one append, so a scout's
 *   checked pages, corrections and wrong documentation are stored together or not at all
 * - An item names the exploration its scout was started for, so that whichever run collects it knows where its findings go;
 *   the findings themselves live only there
 * - A check counts for exactly the text and source it was made on (`isChecked`): the digests hold no version, author or
 *   time, so confirming a page keeps it checked
 *   - Changing what a digest is computed from makes every page unchecked again
 * - Every read goes through `readStoreLog`, also before an append: a malformed log fails both and is never rewritten
 * - Consumes the map's reads (ts/notes), ts/store.ts and memory-store's Log; provides the records to the check pass
 */
import { createHash } from "node:crypto";
import { join } from "node:path";
import { json, line, Log, record } from "../../plugin-kit.ts";
import { readCurrentBaselines, readNotes } from "../notes/read.ts";
import { readDirectories } from "../notes/snapshot.ts";
import type { FileNote } from "../notes/types.ts";
import { prepareStoreForAppend, readStoreLog, resolveStore, type ResolvedStore } from "../store.ts";
import type { DirectoryPath } from "../types.ts";
import type { PageKind, PageState, SettledCheck, StartedCheck } from "./types.ts";

const CHECK_LOG_FILE = "checks.jsonl";
const ROOT_DIRECTORY = "";

type Settlement = Omit<SettledCheck, "scoutId">;

const checkRecord = record("check", {
  describe: "One scout's check of pages of the map",
  fields: {
    scout_id: line({ required: true }),
    pages: json<PageState[]>(),
    exploration: line({ nullable: true }),
    /** Null while the check is open. */
    settlement: json<Settlement>({ nullable: true }),
  },
});

const checkLog = (store: ResolvedStore): Log<typeof checkRecord.fields> =>
  new Log(checkRecord, join(store.directory, CHECK_LOG_FILE), {});

const digestOf = (value: unknown): string => createHash("sha256").update(JSON.stringify(value)).digest("hex");

/** Every stored page of `kind` whose file or directory is in the map of the working tree now, by path. */
export async function readPageStates(repositoryDir: string, kind: PageKind): Promise<Map<string, PageState>> {
  const { directories, headers } = await readDirectories(repositoryDir);
  const filePaths = [...headers.keys()];
  if (kind === "note") return noteStates(repositoryDir, filePaths);

  const contentHashes = await readContentHashes(repositoryDir, filePaths);
  const states = new Map<string, PageState>();
  for (const { path, overview } of directories) {
    if (overview === null) continue;
    const filesBelow = contentHashes.filter(([filePath]) => isBelow(path, filePath));
    states.set(path, { kind, path, textDigest: digestOf(overview.parts), sourceDigest: digestOf(filesBelow) });
  }
  return states;
}

/** The noted files; one without content (missing on disk) has no source a check could compare with and is left out. */
async function noteStates(repositoryDir: string, filePaths: readonly string[]): Promise<Map<string, PageState>> {
  const states = new Map<string, PageState>();
  for (const [path, { note, contentHash }] of await readNotes(repositoryDir, filePaths)) {
    if (note === null || contentHash === null) continue;
    states.set(path, { kind: "note", path, textDigest: digestOf(noteText(note)), sourceDigest: contentHash });
  }
  return states;
}

/** The words of a note in a fixed order. */
function noteText(note: FileNote): unknown[] {
  const { summary, entry = null, description, consumes, provides, invariants, state, facts } = note;
  return [summary, entry, description, consumes, provides, invariants, state, facts];
}

/** Each file with its content hash, null without content, sorted by path. */
async function readContentHashes(repositoryDir: string, filePaths: readonly string[]): Promise<[string, string | null][]> {
  const { directory: parseCacheDirectory } = await resolveStore(repositoryDir);
  const baselines = await readCurrentBaselines(repositoryDir, filePaths, parseCacheDirectory);
  return [...filePaths].sort().map((path) => [path, baselines.get(path)?.content ?? null]);
}

const isBelow = (directory: DirectoryPath, filePath: string): boolean =>
  directory === ROOT_DIRECTORY || filePath.startsWith(`${directory}/`);

/** The open and the settled checks, each in the order they were started. */
export async function readCheckLog(store: ResolvedStore): Promise<{ open: StartedCheck[]; settled: SettledCheck[] }> {
  const open: StartedCheck[] = [];
  const settled: SettledCheck[] = [];
  for (const { scout_id: scoutId, pages, exploration, settlement } of await readStoreLog(checkLog(store))) {
    if (settlement === null) open.push({ scoutId, pages, exploration });
    else settled.push({ scoutId, ...settlement });
  }
  return { open, settled };
}

/** Remember a scout as open; throws when the log already holds a check of it. */
export async function recordStartedCheck(store: ResolvedStore, { scoutId, pages, exploration }: StartedCheck): Promise<void> {
  const log = checkLog(store);
  await readStoreLog(log);
  await prepareStoreForAppend(store);
  await log.appendWith(({ items }) => {
    const isRecorded = items.some((item) => item.scout_id === scoutId);
    if (isRecorded) throw new Error(`the check of scout ${scoutId} is already recorded in ${log.file}`);
    return [{ op: "add", data: { scout_id: scoutId, pages, exploration, settlement: null } }];
  }, authorOf(scoutId));
}

/** Close the started check of the scout; throws when it has no open one. */
export async function settleCheck(store: ResolvedStore, { scoutId, checked, corrections, wrongDocumentation }: SettledCheck): Promise<void> {
  const log = checkLog(store);
  await readStoreLog(log);
  await prepareStoreForAppend(store);
  await log.appendWith(({ items }) => {
    const openItem = items.find((item) => item.scout_id === scoutId && item.settlement === null);
    if (openItem === undefined) throw new Error(`scout ${scoutId} has no open check in ${log.file}`);
    return [{ op: "edit", id: openItem.id, data: { settlement: { checked, corrections, wrongDocumentation } } }];
  }, authorOf(scoutId));
}

const authorOf = (scoutId: string): string => `scout:${scoutId}`;

/** Whether a settled check covers `page` with the text and source it has now. */
export function isChecked(page: PageState, settled: readonly SettledCheck[]): boolean {
  const isSameState = (checked: PageState): boolean =>
    checked.kind === page.kind &&
    checked.path === page.path &&
    checked.textDigest === page.textDigest &&
    checked.sourceDigest === page.sourceDigest;
  return settled.some(({ checked }) => checked.some(isSameState));
}

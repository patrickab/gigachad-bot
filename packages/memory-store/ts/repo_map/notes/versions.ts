/**
 * The stored versions of file notes: one add-only memory-store Log per file, `notes/<path>.jsonl` under the resolved store.
 *
 * - Consumes memory-store (`Log`), the checked read and `prepareStoreForAppend` of ts/store.ts and the shapes of ts/notes/types.ts; knows nothing of git
 * - Every read goes through `readStoreLog`: a malformed log fails (`store_malformed`)
 * - A read creates nothing; an append prepares the store through `prepareStoreForAppend` and touches the file's own log only
 * - A version's id is its item id (unique within the file's log), its time the item's `at`
 * - A version stores the note's text only when it differs from the text in force; a confirmation stores null in
 *   all eight text fields and keeps its baseline, author and time
 *   - The text includes the optional `entry` line: stored null when absent, so whether a version has text is decided
 *     by `summary` alone; a log written before `entry` existed reads without the key
 *   - The text in force at a version: that of the latest version at or before it with text (`summary` not null)
 *   - Every version is answered with the text in force at it, so readers never see a confirmation without text
 *   - The first version of a log must have text, else the read fails with `store_malformed`
 *   - Logs whose confirmations carry text (written before this rule) read by the same rule, unconverted
 * - A file's note is chosen by content (`notesForContents`): of its versions the newest whose baseline has the content the
 *   file has in the tree read, else the newest. Worktrees share one store, so the newest version alone may describe
 *   another checkout's content. A confirmation counts for the content it confirmed
 * - Whether an append is stored without text compares with the text in force at the end of the log, whichever version
 *   the writer read: a version stored without text reads with exactly that text
 * - Orphan notes (logs under a path that is no file of a given set: the candidates a moved file carries) are found by
 *   one listing of `notes/`; entries that are no `.jsonl` file (lock and temporary files) are skipped
 * - Provides `versionsOfNotes`, `notesForContents`, `latestNotes`, `orphanNotes`, `noteVersions`, `appendNote` and `noteContentOf` to ts/notes/read.ts and the writers of notes,
 *   `noteLogFiles` to ts/notes/kept-snapshot.ts
 */
import { readdir } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { Log, ifMissing, line, lines, record, text, type Action, type Item } from "../../plugin-kit.ts";
import { prepareStoreForAppend, readStoreLog, type ResolvedStore } from "../store.ts";
import { RepoMapError, type Author } from "../types.ts";
import type { ContentHash, FileNote } from "./types.ts";

/** What a note was written or confirmed against, computed by the tool. */
export interface NoteBaseline {
  /** Of the file's content. */
  content: ContentHash;
  /** Each file it imported then (and that had content) -> that file's content hash. */
  imports: Record<string, ContentHash>;
}

/** The text parts of a note as they are stored. */
export type NoteContent = Pick<FileNote, "summary" | "description" | "consumes" | "provides" | "invariants" | "state" | "facts" | "entry">;

export interface StoredNote {
  path: string;
  note: FileNote;
  baseline: NoteBaseline;
}

export interface NoteAppend {
  path: string;
  content: NoteContent;
  author: Author;
  baseline: NoteBaseline;
}

const NOTES_DIRECTORY = "notes";
const LOG_EXTENSION = ".jsonl";

const NOTE_TEXT_PARTS = ["summary", "description", "consumes", "provides", "invariants", "state", "facts", "entry"] as const;

/** The eight text fields are null in a confirmation; `entry` is null too in a version with text and no entry. */
const noteVersion = record("note", {
  describe: "One version of the note of a file",
  fields: {
    summary: line({ nullable: true }),
    description: text({ nullable: true }),
    consumes: lines({ nullable: true }),
    provides: lines({ nullable: true }),
    invariants: lines({ nullable: true }),
    state: lines({ nullable: true }),
    facts: lines({ nullable: true }),
    entry: line({ nullable: true }),
    author_role: line(),
    author_id: line(),
    /** The NoteBaseline as JSON. */
    baseline: text(),
  },
});

type NoteItem = Item<typeof noteVersion.fields>;

const noteLog = (store: ResolvedStore, path: string): Log<typeof noteVersion.fields> =>
  new Log(noteVersion, join(store.directory, NOTES_DIRECTORY, `${path}${LOG_EXTENSION}`), {});

/** Every version of the log, oldest first, each with the text in force at it. */
function storedVersions(path: string, logFile: string, items: readonly NoteItem[]): StoredNote[] {
  const itemsBySeq = [...items].sort((first, second) => first.seq - second.seq);
  let textInForce: NoteContent | undefined;
  return itemsBySeq.map((item) => {
    textInForce = textOfVersion(item) ?? textInForce;
    if (textInForce === undefined) {
      throw new RepoMapError("store_malformed", `store file ${logFile} starts with a note version without text; expected its first version to hold the note's text`);
    }
    return storedNote(path, item, textInForce);
  });
}

/** The text a version stores; null for a confirmation. */
function textOfVersion(item: NoteItem): NoteContent | null {
  if (item.summary === null) return null;
  const entry = item.entry ?? undefined;
  return {
    ...(entry === undefined ? {} : { entry }),
    summary: item.summary,
    description: item.description ?? "",
    consumes: item.consumes ?? [],
    provides: item.provides ?? [],
    invariants: item.invariants ?? [],
    state: item.state ?? [],
    facts: item.facts ?? [],
  };
}

function storedNote(path: string, item: NoteItem, textInForce: NoteContent): StoredNote {
  const note: FileNote = {
    ...textInForce,
    version: item.id,
    author: { role: item.author_role, id: item.author_id },
    time: item.at,
  };
  return { path, note, baseline: JSON.parse(item.baseline) as NoteBaseline };
}

/** The text parts of a stored note. */
export function noteContentOf({ note }: StoredNote): NoteContent {
  const { summary, description, consumes, provides, invariants, state, facts, entry } = note;
  return { summary, description, consumes, provides, invariants, state, facts, ...(entry === undefined ? {} : { entry }) };
}

const CONFIRMATION_TEXT = Object.fromEntries(NOTE_TEXT_PARTS.map((part) => [part, null]));

function isSameText(first: NoteContent, second: NoteContent): boolean {
  return NOTE_TEXT_PARTS.every((part) => JSON.stringify(first[part]) === JSON.stringify(second[part]));
}

/** Every version of the note of `path`, oldest first, each with the text in force at it; [] without one. */
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]> {
  const log = noteLog(store, path);
  return storedVersions(path, log.file, await readStoreLog(log));
}

/** Every version of the note of each of `paths` that has one, oldest first. */
export async function versionsOfNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote[]>> {
  const versionsByPath = new Map<string, StoredNote[]>();
  // One log after the other: a large tree must not open every log at once.
  for (const path of paths) {
    const versions = await noteVersions(store, path);
    if (versions.length > 0) versionsByPath.set(path, versions);
  }
  return versionsByPath;
}

/**
 * The note of each file of `versionsByPath`: its newest version for the content the file has, else its newest version.
 *
 * `contentHashOf` answers the hash of a file's content in the tree read, null without content.
 */
export function notesForContents(
  versionsByPath: ReadonlyMap<string, readonly StoredNote[]>,
  contentHashOf: (path: string) => ContentHash | null,
): Map<string, StoredNote> {
  const notes = new Map<string, StoredNote>();
  for (const [path, versions] of versionsByPath) {
    const contentHash = contentHashOf(path);
    const newestForContent = versions.findLast(({ baseline }) => baseline.content === contentHash);
    notes.set(path, newestForContent ?? versions.at(-1)!);
  }
  return notes;
}

/** The latest version of the note of each of `paths` that has one, whatever content it was written for. */
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>> {
  return notesForContents(await versionsOfNotes(store, paths), () => null);
}

/** The absolute path of every note log of the store, sorted; one listing of `notes/`. */
export async function noteLogFiles(store: ResolvedStore): Promise<string[]> {
  const notesDirectory = join(store.directory, NOTES_DIRECTORY);
  const entries = await ifMissing(readdir(notesDirectory, { recursive: true, withFileTypes: true }), []);
  const logEntries = entries.filter((entry) => entry.isFile() && entry.name.endsWith(LOG_EXTENSION));
  return logEntries.map((entry) => join(entry.parentPath, entry.name)).sort();
}

/** The latest version of every note stored under a path not in `files`; each log opened once. */
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]> {
  const notesDirectory = join(store.directory, NOTES_DIRECTORY);
  const loggedPaths = (await noteLogFiles(store))
    .map((logFile) => relative(notesDirectory, logFile).split(sep).join("/"))
    .map((logPath) => logPath.slice(0, -LOG_EXTENSION.length));
  const orphanPaths = loggedPaths.filter((path) => !files.has(path)).sort();
  const latestOfOrphans = await latestNotes(store, orphanPaths);
  return [...latestOfOrphans.values()];
}

/**
 * Append one version to the log of `next.path`; answers it as stored, with the text in force.
 * - `next.content` equal to the text in force is stored as a confirmation, without text
 * - Decided under the log's lock, so a concurrent write with other text is never confirmed by mistake
 */
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote> {
  const log = noteLog(store, next.path);
  // A checked read first: a malformed log fails before anything is written.
  await readStoreLog(log);
  await prepareStoreForAppend(store);

  let itemsBefore: NoteItem[] = [];
  const appended = await log.appendWith((view) => {
    itemsBefore = view.items;
    const latest = storedVersions(next.path, log.file, itemsBefore).at(-1);
    const isConfirmation = latest !== undefined && isSameText(noteContentOf(latest), next.content);
    const storedText = isConfirmation ? CONFIRMATION_TEXT : { ...next.content, entry: next.content.entry ?? null };
    const data = { ...storedText, author_role: next.author.role, author_id: next.author.id, baseline: JSON.stringify(next.baseline) };
    return [{ op: "add", data }];
  }, `${next.author.role}:${next.author.id}`);

  const [action] = appended as [Action];
  const item = { id: action.id, seq: action.seq, at: action.at, by: action.by, ...action.data } as NoteItem;
  return storedVersions(next.path, log.file, [...itemsBefore, item]).at(-1) as StoredNote;
}

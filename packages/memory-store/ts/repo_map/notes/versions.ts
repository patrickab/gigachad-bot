/**
 * The stored versions of file notes: reads and appends them, and chooses the version that fits a file's content.
 *
 * A damaged log fails with `store_malformed`; a read creates nothing.
 */
import { readdir } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { Log, ifMissing, line, lines, record, text, type Action, type Item } from "../../plugin-kit.ts";
import { recordFileRead } from "../file-reads.ts";
import { appendToStoreLog, readStoreLog, type ResolvedStore } from "../store.ts";
import { RepoMapError, type Author } from "../types.ts";
import { NOTE_LISTS } from "./render.ts";
import type { ContentHash, FileNote } from "./types.ts";

/** What a note was written or confirmed against. */
export interface NoteBaseline {
  content: ContentHash;
  /** Each file it imported then and that had content -> that file's content hash. */
  imports: Record<string, ContentHash>;
}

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

const NOTE_TEXT_PARTS = ["summary", "description", ...NOTE_LISTS.map(([, list]) => list), "entry"] as const;

/** A version without text (every text part null) confirms the text before it; with text only `entry` may be null. */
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
    /** A NoteBaseline as JSON. */
    baseline: text(),
  },
});

type NoteItem = Item<typeof noteVersion.fields>;

const noteLog = (store: ResolvedStore, path: string): Log<typeof noteVersion.fields> =>
  new Log(noteVersion, join(store.directory, NOTES_DIRECTORY, `${path}${LOG_EXTENSION}`), {});

/** The versions of `items`, oldest first, a confirmation with the text it confirms. */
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
  // A log written before `entry` existed has no such field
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

export function noteContentOf({ note }: StoredNote): NoteContent {
  const { summary, description, consumes, provides, invariants, state, facts, entry } = note;
  return { summary, description, consumes, provides, invariants, state, facts, ...(entry === undefined ? {} : { entry }) };
}

const CONFIRMATION_TEXT = Object.fromEntries(NOTE_TEXT_PARTS.map((part) => [part, null]));

function isSameText(first: NoteContent, second: NoteContent): boolean {
  return NOTE_TEXT_PARTS.every((part) => JSON.stringify(first[part]) === JSON.stringify(second[part]));
}

/** Every version of the note of `path`, oldest first, a confirmation with the text it confirms. */
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]> {
  const log = noteLog(store, path);
  return storedVersions(path, log.file, await readStoreLog(log));
}

/** `noteVersions` of each of `paths` that has a note. */
export async function versionsOfNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote[]>> {
  const versionsByPath = new Map<string, StoredNote[]>();
  // One log after the other: a large tree must not open every log at once
  for (const path of paths) {
    const versions = await noteVersions(store, path);
    if (versions.length > 0) versionsByPath.set(path, versions);
  }
  return versionsByPath;
}

/** Of the versions of each note the newest for the content its file has, else the newest. */
export function notesForContents(
  versionsByPath: ReadonlyMap<string, readonly StoredNote[]>,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Map<string, StoredNote> {
  const notes = new Map<string, StoredNote>();
  for (const [path, versions] of versionsByPath) {
    const contentHash = contentHashes.get(path);
    const newestForContent = versions.findLast(({ baseline }) => baseline.content === contentHash);
    notes.set(path, newestForContent ?? versions.at(-1)!);
  }
  return notes;
}

/** The latest version of the note of each of `paths` that has one, whatever content it was written for. */
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>> {
  return notesForContents(await versionsOfNotes(store, paths), new Map());
}

/** Every path a note is stored under. */
async function notedPaths(store: ResolvedStore): Promise<string[]> {
  const notesDirectory = join(store.directory, NOTES_DIRECTORY);
  recordFileRead(notesDirectory);
  const entries = await ifMissing(readdir(notesDirectory, { recursive: true, withFileTypes: true }), []);
  const directories = entries.filter((entry) => entry.isDirectory());
  for (const directory of directories) recordFileRead(join(directory.parentPath, directory.name));
  const logEntries = entries.filter((entry) => entry.isFile() && entry.name.endsWith(LOG_EXTENSION));
  return logEntries
    .map((entry) => relative(notesDirectory, join(entry.parentPath, entry.name)).split(sep).join("/"))
    .map((logPath) => logPath.slice(0, -LOG_EXTENSION.length));
}

/** The latest version of every note stored under a path not in `files`. */
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]> {
  const loggedPaths = await notedPaths(store);
  const orphanPaths = loggedPaths.filter((path) => !files.has(path)).sort();
  const latestOfOrphans = await latestNotes(store, orphanPaths);
  return [...latestOfOrphans.values()];
}

/** Append one version to the log of `next.path` and answer it; the same text as the newest version's is stored as a confirmation. */
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote> {
  const log = noteLog(store, next.path);
  let itemsBefore: NoteItem[] = [];
  // Decided under the log's lock, so a concurrent write with other text is never confirmed by mistake
  const appended = await appendToStoreLog(store, log, (view) => {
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

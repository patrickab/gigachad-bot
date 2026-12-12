/**
 * The stored versions of file notes: one add-only memory-store Log per file, `notes/<path>.jsonl` under the resolved store.
 *
 * - Consumes memory-store (`Log`), the checked read and `prepareStoreForAppend` of ts/store.ts and the shapes of ts/notes/types.ts; knows nothing of git
 * - Every read goes through `readStoreLog`: a conflicted or malformed log fails (`store_conflict`, `store_malformed`)
 * - A read creates nothing; an append prepares the store through `prepareStoreForAppend` (nothing extra inside the
 *   repository) and touches the file's own log only
 * - A version's id is its item id (unique within the file's log), its time the item's `at`
 * - Provides `latestNotes`, `noteVersions` and `appendNote` to ts/notes/read.ts and the writers of notes
 */
import { join } from "node:path";
import { Log, line, lines, record, text, type Item } from "memory-store";
import { prepareStoreForAppend, readStoreLog, type ResolvedStore } from "../store.ts";
import type { Author } from "../types.ts";
import type { ContentHash, FileNote } from "./types.ts";

/** What a note was written or confirmed against, computed by the tool. */
export interface NoteBaseline {
  /** Of the file's content. */
  content: ContentHash;
  /** Each file it imported then (and that had content) -> that file's content hash. */
  imports: Record<string, ContentHash>;
}

/** The text parts of a note as they are stored. */
export type NoteContent = Pick<FileNote, "summary" | "description" | "consumes" | "provides" | "invariants" | "state" | "facts">;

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

const noteVersion = record("note", {
  describe: "One version of the note of a file",
  fields: {
    summary: line(),
    description: text(),
    consumes: lines(),
    provides: lines(),
    invariants: lines(),
    state: lines(),
    facts: lines(),
    author_role: line(),
    author_id: line(),
    /** The NoteBaseline as JSON. */
    baseline: text(),
  },
});

type NoteItem = Item<typeof noteVersion.fields>;

const noteLog = (store: ResolvedStore, path: string): Log<typeof noteVersion.fields> =>
  new Log(noteVersion, join(store.directory, NOTES_DIRECTORY, `${path}${LOG_EXTENSION}`), {});

function storedNote(path: string, item: NoteItem): StoredNote {
  const note: FileNote = {
    summary: item.summary,
    description: item.description,
    consumes: item.consumes,
    provides: item.provides,
    invariants: item.invariants,
    state: item.state,
    facts: item.facts,
    version: item.id,
    author: { role: item.author_role, id: item.author_id },
    time: item.at,
  };
  return { path, note, baseline: JSON.parse(item.baseline) as NoteBaseline };
}

/** Every version of the note of `path`, oldest first; [] without one. */
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]> {
  const items = await readStoreLog(noteLog(store, path));
  const itemsBySeq = items.sort((first, second) => first.seq - second.seq);
  return itemsBySeq.map((item) => storedNote(path, item));
}

/** The latest version of the note of each of `paths` that has one. */
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>> {
  const latest = new Map<string, StoredNote>();
  // One log after the other: a large tree must not open every log at once.
  for (const path of paths) {
    const newest = (await noteVersions(store, path)).at(-1);
    if (newest !== undefined) latest.set(path, newest);
  }
  return latest;
}

/** Append one version to the log of `next.path`; answers it as stored. */
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote> {
  await prepareStoreForAppend(store);
  const item = await noteLog(store, next.path).add(
    {
      ...next.content,
      author_role: next.author.role,
      author_id: next.author.id,
      baseline: JSON.stringify(next.baseline),
    },
    `${next.author.role}:${next.author.id}`,
  );
  return storedNote(next.path, item);
}

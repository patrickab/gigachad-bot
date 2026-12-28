/** Writes and confirms file notes, each checked against the working tree as it is now. */
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import { checkAuthor } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { carriedNotes, readCurrentFiles, type CurrentFile } from "./read.ts";
import { fileStatus } from "./status.ts";
import type { ContentHash, FileEntry, NoteText, NoteWrite, NoteWriteResult, NotesConfirm, NotesWrite } from "./types.ts";
import { appendNote, noteContentOf, notesForContents, versionsOfNotes, type NoteBaseline, type NoteContent, type StoredNote } from "./versions.ts";

/** A file with content. */
type NotableFile = CurrentFile & { baseline: NoteBaseline };

const NOTE_LISTS = ["consumes", "provides", "invariants", "state", "facts"] as const;

/** Store one new version of the note of `write.path` and answer its entry; throws when the note is refused. */
export async function writeNote(write: NoteWrite): Promise<FileEntry> {
  const { repositoryDir, store, root, author } = write;
  const [result] = await writeNotes({ repositoryDir, store, root, author, notes: [write] });
  if ("error" in result!) throw result.error;
  return result!.entry;
}

/** Store one new version per accepted note and answer one result per note, in the given order; a refused note blocks no other. */
export async function writeNotes(write: NotesWrite): Promise<NoteWriteResult[]> {
  checkAuthor(write.author);
  const store = await resolveStore(write.repositoryDir, write);
  const paths = write.notes.map((note) => note.path);
  const currentFiles = await readCurrentFiles(write.repositoryDir, paths, store.directory);

  const results: NoteWriteResult[] = [];
  for (const note of write.notes) {
    try {
      const content = checkedNoteContent(note);
      const file = notableFile(currentFiles, note.path);
      if (file.baseline.content !== note.contentHash) throw contentChanged(note.path);
      const stored = await appendNote(store, { path: note.path, content, author: write.author, baseline: file.baseline });
      results.push({ path: note.path, entry: entryOf(stored, file) });
    } catch (error) {
      results.push({ path: note.path, error: error as Error });
    }
  }
  return results;
}

/** Confirm for the content now the note a read of this checkout shows for each path, and answer the entries sorted by path; one refused path stores nothing. */
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]> {
  checkAuthor(confirm.author);
  const paths = [...new Set(confirm.paths)].sort();
  const store = await resolveStore(confirm.repositoryDir, confirm);
  const currentFiles = await readCurrentFiles(confirm.repositoryDir, paths, store.directory);
  const contentHashes = contentHashesOf(currentFiles);
  const ownNotes = notesForContents(await versionsOfNotes(store, paths), contentHashes);
  const unnotedHashes = new Map([...contentHashes].filter(([path]) => !ownNotes.has(path)));
  const carried = await carriedNotes(confirm.repositoryDir, store, unnotedHashes);

  const confirmations = paths.map((path) => {
    checkIsFile(currentFiles, path);
    const stored = ownNotes.get(path) ?? carried.get(path);
    if (stored === undefined) throw new RepoMapError("no_note", `"${path}" has no note to confirm; write one first`);
    return { path, content: noteContentOf(stored), file: notableFile(currentFiles, path) };
  });

  const entries: FileEntry[] = [];
  for (const { path, content, file } of confirmations) {
    const stored = await appendNote(store, { path, content, author: confirm.author, baseline: file.baseline });
    entries.push(entryOf(stored, file));
  }
  return entries;
}

function contentHashesOf(currentFiles: ReadonlyMap<string, CurrentFile>): Map<string, ContentHash> {
  const contentHashes = new Map<string, ContentHash>();
  for (const [path, { baseline }] of currentFiles) {
    if (baseline !== null) contentHashes.set(path, baseline.content);
  }
  return contentHashes;
}

function checkIsFile(currentFiles: ReadonlyMap<string, CurrentFile>, path: string): void {
  if (currentFiles.has(path)) return;
  throw new RepoMapError("no_such_file", `"${path}" is no file of the module map; expected a repository-relative path of a tracked file that is no test file and is not excluded`);
}

/** The file `path` of the working tree; throws `no_such_file`, or `content_changed` when it has no content. */
function notableFile(currentFiles: ReadonlyMap<string, CurrentFile>, path: string): NotableFile {
  checkIsFile(currentFiles, path);
  const { baseline, imports } = currentFiles.get(path)!;
  if (baseline === null) throw contentChanged(path);
  return { baseline, imports };
}

/** The trimmed text of a note; `invalid_note` naming the first part that breaks its rule. */
function checkedNoteContent(text: NoteText): NoteContent {
  const summary = checkedLine("summary", text.summary);
  const lists = Object.fromEntries(NOTE_LISTS.map((list) => [list, checkedLines(list, text[list] ?? [])]));
  const entry = text.entry === undefined ? {} : { entry: checkedLine("entry", text.entry) };
  return { summary, description: text.description.trim(), ...lists, ...entry } as NoteContent;
}

function checkedLine(part: "summary" | "entry", value: string): string {
  const trimmed = value.trim();
  if (!isOneLine(trimmed)) throw invalidNote(part, "one non-empty line");
  if (trimmed.length > MAX_LINE_CHARS) throw invalidNote(part, `at most ${MAX_LINE_CHARS} characters, got ${trimmed.length}`);
  return trimmed;
}

function checkedLines(list: (typeof NOTE_LISTS)[number], lines: readonly string[]): string[] {
  return lines.map((line, index) => {
    const trimmed = line.trim();
    if (!isOneLine(trimmed)) throw invalidNote(`${list}[${index}]`, "one non-empty line");
    return trimmed;
  });
}

function isOneLine(trimmed: string): boolean {
  return trimmed !== "" && !/[\r\n]/.test(trimmed);
}

/** The entry a read answers after `stored` was written against `file`. */
function entryOf(stored: StoredNote, { baseline, imports }: NotableFile): FileEntry {
  const facts = { hasHeader: true, contentHash: baseline.content, imports };
  return {
    path: stored.path,
    status: fileStatus(facts, baseline, new Map(Object.entries(baseline.imports))),
    summary: stored.note.summary,
    note: stored.note,
    imports,
  };
}

function invalidNote(part: string, expected: string): RepoMapError {
  return new RepoMapError("invalid_note", `note ${part} must be ${expected}`);
}

function contentChanged(path: string): RepoMapError {
  return new RepoMapError("content_changed", `"${path}" is not the content the note was written against; read the file again`);
}

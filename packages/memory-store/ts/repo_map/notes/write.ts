/**
 * The writing of file notes: `writeNote`, `writeNotes` and `confirmNotes` of the notes contract.
 *
 * - Consumes the author check of ts/pages/page.ts, the line cut of ts/module-map/module-lines.ts, the working-tree
 *   baselines of ts/notes/read.ts and the stored versions of ts/notes/versions.ts
 * - Checks against the working tree only, read once per call through the store's parse cache
 *   - A write checks each note before its own append: a refused note stores nothing and blocks no other
 *   - A confirm checks every path before the first append, so a refusal writes nothing
 *   - A file edited during a call is stored with the baseline of that read, so the next read shows its note stale
 * - The writer supplies text, the content hash it read and its author; the baseline (content and import hashes),
 *   version and time come from the tool
 * - A confirm takes the text of the version a read of this checkout shows (`notesForContents` of ts/notes/versions.ts),
 *   not of a newer one another worktree wrote for other content
 * - Each success appends exactly one version per path, to that file's own log
 * - A path carrying a moved file's note (carriedNotes of ts/notes/read.ts) is confirmed by storing the carried text in
 *   its own log, so the note lives under the new path; the earlier path's log is never written. A write to such a
 *   path stores its own text there likewise
 * - The optional `entry` is one line within the line cut like the summary; a write without it stores a text without entry
 * - A confirm, and a write whose trimmed text (entry included) equals the text in force at the end of the log, is stored as a confirmation without text
 *   (appendNote of ts/notes/versions.ts decides); the answered note still holds the text in force
 * - The answered entries are built from what was stored (state current), not read again: an import without
 *   content is in no baseline and so is missing from the entry's `imports`
 */
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import { checkAuthor } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { carriedNotes, readCurrentBaselines } from "./read.ts";
import type { ContentHash, FileEntry, NoteText, NoteWrite, NoteWriteResult, NotesConfirm, NotesWrite } from "./types.ts";
import { appendNote, noteContentOf, notesForContents, versionsOfNotes, type NoteBaseline, type NoteContent, type StoredNote } from "./versions.ts";

const NOTE_LISTS = ["consumes", "provides", "invariants", "state", "facts"] as const;

/** Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. */
export async function writeNote(write: NoteWrite): Promise<FileEntry> {
  const { repositoryDir, store, root, author } = write;
  const [result] = await writeNotes({ repositoryDir, store, root, author, notes: [write] });
  if ("error" in result!) throw result.error;
  return result!.entry;
}

/**
 * Store one new version per accepted note; answers one result per element of `write.notes`, in the given order.
 *
 * - An invalid author or a failed read of the working tree rejects the call before anything is written
 */
export async function writeNotes(write: NotesWrite): Promise<NoteWriteResult[]> {
  checkAuthor(write.author);
  const store = await resolveStore(write.repositoryDir, write);
  const paths = write.notes.map((note) => note.path);
  const baselines = await readCurrentBaselines(write.repositoryDir, paths, store.directory);

  const results: NoteWriteResult[] = [];
  for (const note of write.notes) {
    try {
      const checkedNote = { path: note.path, content: checkedNoteContent(note), author: write.author, baseline: writtenBaseline(baselines, note) };
      results.push({ path: note.path, entry: currentEntry(await appendNote(store, checkedNote)) });
    } catch (error) {
      results.push({ path: note.path, error: error as Error });
    }
  }
  return results;
}

/** Store for each path one confirmation of the note this checkout reads against the content now; answers the entries sorted by path. */
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]> {
  checkAuthor(confirm.author);
  const paths = [...new Set(confirm.paths)].sort();
  const store = await resolveStore(confirm.repositoryDir, confirm);
  const baselines = await readCurrentBaselines(confirm.repositoryDir, paths, store.directory);
  const ownNotes = notesForContents(await versionsOfNotes(store, paths), (path) => baselines.get(path)?.content ?? null);
  const carried = await carriedNotes(confirm.repositoryDir, store, contentHashesWithoutOwnNote(baselines, ownNotes));

  const confirmations = paths.map((path) => {
    const baseline = baselineOfFile(baselines, path);
    const stored = ownNotes.get(path) ?? carried.get(path);
    if (stored === undefined) throw new RepoMapError("no_note", `"${path}" has no note to confirm; write one first`);
    if (baseline === null) throw contentChanged(path);
    return { path, content: noteContentOf(stored), author: confirm.author, baseline };
  });

  const entries: FileEntry[] = [];
  for (const confirmation of confirmations) entries.push(currentEntry(await appendNote(store, confirmation)));
  return entries;
}

/** The content hash now of each file that has content and no own note: the candidates for carrying a moved file's note. */
function contentHashesWithoutOwnNote(
  baselines: ReadonlyMap<string, NoteBaseline | null>,
  ownNotes: ReadonlyMap<string, StoredNote>,
): Map<string, ContentHash> {
  const contentHashes = new Map<string, ContentHash>();
  for (const [path, baseline] of baselines) {
    if (baseline !== null && !ownNotes.has(path)) contentHashes.set(path, baseline.content);
  }
  return contentHashes;
}

/** The baseline of `path` now; `no_such_file` when it is no file of the working tree, null when it has no content. */
function baselineOfFile(baselines: ReadonlyMap<string, NoteBaseline | null>, path: string): NoteBaseline | null {
  const baseline = baselines.get(path);
  if (baseline === undefined) {
    throw new RepoMapError("no_such_file", `"${path}" is no file of the module map; expected a repository-relative path of a tracked file that is no test file and is not excluded`);
  }
  return baseline;
}

/** The baseline of the note's file now; `content_changed` when its content is not what the writer read. */
function writtenBaseline(baselines: ReadonlyMap<string, NoteBaseline | null>, note: NotesWrite["notes"][number]): NoteBaseline {
  const baseline = baselineOfFile(baselines, note.path);
  if (baseline === null || baseline.content !== note.contentHash) throw contentChanged(note.path);
  return baseline;
}

/** The trimmed text of a note; `invalid_note` naming the first part that breaks its rule. */
function checkedNoteContent(text: NoteText): NoteContent {
  const summary = checkedLine("summary", text.summary);
  const lists = Object.fromEntries(NOTE_LISTS.map((list) => [list, checkedLines(list, text[list] ?? [])]));
  const entry = text.entry === undefined ? {} : { entry: checkedLine("entry", text.entry) };
  return { summary, description: text.description.trim(), ...lists, ...entry } as NoteContent;
}

/** The trimmed line of a one-line part within the line cut. */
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

function currentEntry(stored: StoredNote): FileEntry {
  return {
    path: stored.path,
    status: { state: "current" },
    summary: stored.note.summary,
    note: stored.note,
    imports: Object.keys(stored.baseline.imports).sort(),
  };
}

function invalidNote(part: string, expected: string): RepoMapError {
  return new RepoMapError("invalid_note", `note ${part} must be ${expected}`);
}

function contentChanged(path: string): RepoMapError {
  return new RepoMapError("content_changed", `"${path}" is not the content the note was written against; read the file again`);
}

/**
 * The writing of file notes: `writeNote` and `confirmNotes` of the notes contract.
 *
 * - Consumes the author check of ts/pages/page.ts, the line cut of ts/module-map/module-lines.ts, the working-tree
 *   baselines of ts/notes/read.ts and the stored versions of ts/notes/versions.ts
 * - Checks against the working tree only; every check runs before the first append, so a refusal writes nothing
 * - The writer supplies text, the content hash it read and its author; the baseline (content and import hashes),
 *   version and time come from the tool
 * - Each success appends exactly one version per path, to that file's own log
 * - The answered entries are built from what was stored (state current), not read again: an import without
 *   content is in no baseline and so is missing from the entry's `imports`
 */
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import { checkAuthor } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { readCurrentBaselines } from "./read.ts";
import type { FileEntry, NoteText, NoteWrite, NotesConfirm } from "./types.ts";
import { appendNote, latestNotes, type NoteBaseline, type NoteContent, type StoredNote } from "./versions.ts";

const NOTE_LISTS = ["consumes", "provides", "invariants", "state", "facts"] as const;

/** Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. */
export async function writeNote(write: NoteWrite): Promise<FileEntry> {
  checkAuthor(write.author);
  const content = checkedNoteContent(write);
  const baselines = await readCurrentBaselines(write.repositoryDir, [write.path]);
  const baseline = baselineOfFile(baselines, write.path);
  if (baseline === null || baseline.content !== write.contentHash) throw contentChanged(write.path);

  const store = await resolveStore(write.repositoryDir, write);
  const stored = await appendNote(store, { path: write.path, content, author: write.author, baseline });
  return currentEntry(stored);
}

/** Store for each path one new version with its latest text against the content now; answers the entries sorted by path. */
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]> {
  checkAuthor(confirm.author);
  const paths = [...new Set(confirm.paths)].sort();
  const store = await resolveStore(confirm.repositoryDir, confirm);
  const baselines = await readCurrentBaselines(confirm.repositoryDir, paths);
  const latest = await latestNotes(store, paths);

  const confirmations = paths.map((path) => {
    const baseline = baselineOfFile(baselines, path);
    const stored = latest.get(path);
    if (stored === undefined) throw new RepoMapError("no_note", `"${path}" has no note to confirm; write one first`);
    if (baseline === null) throw contentChanged(path);
    return { path, content: noteContentOf(stored), author: confirm.author, baseline };
  });

  const entries: FileEntry[] = [];
  for (const confirmation of confirmations) entries.push(currentEntry(await appendNote(store, confirmation)));
  return entries;
}

/** The baseline of `path` now; `no_such_file` when it is no file of the working tree, null when it has no content. */
function baselineOfFile(baselines: ReadonlyMap<string, NoteBaseline | null>, path: string): NoteBaseline | null {
  const baseline = baselines.get(path);
  if (baseline === undefined) {
    throw new RepoMapError("no_such_file", `"${path}" is no file of the module map; expected a repository-relative path of a tracked file that is no test file and is not excluded`);
  }
  return baseline;
}

/** The trimmed text of a note; `invalid_note` naming the first part that breaks its rule. */
function checkedNoteContent(text: NoteText): NoteContent {
  const summary = text.summary.trim();
  if (!isOneLine(summary)) throw invalidNote("summary", "one non-empty line");
  if (summary.length > MAX_LINE_CHARS) throw invalidNote("summary", `at most ${MAX_LINE_CHARS} characters, got ${summary.length}`);

  const lists = Object.fromEntries(NOTE_LISTS.map((list) => [list, checkedLines(list, text[list] ?? [])]));
  return { summary, description: text.description.trim(), ...lists } as NoteContent;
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

function noteContentOf({ note }: StoredNote): NoteContent {
  const { summary, description, consumes, provides, invariants, state, facts } = note;
  return { summary, description, consumes, provides, invariants, state, facts };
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

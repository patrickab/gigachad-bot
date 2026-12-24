/**
 * Renders file notes as compact markdown for agents (tool answers, contexts) and people (the CLI).
 *
 * - Consumes the NoteRead, FileNote and FileStatus of ts/notes/types.ts; pure, no I/O
 * - Provides `renderNote` (one file read whole), `noteLines` (the note's text alone, for a file's rendered page
 *   and the check pass) and `stateMarker` (the one home of the state markers the module map and the views share)
 * - `noteLines` shows the entry line when the note has one, so a writer reading a note back sees the whole text it replaces
 * - `noteLines` holds nothing of the file's state, so each user shows the state its own way
 * - A carried note (`carriedFrom`) names the earlier path it is stored under in `renderNote`
 */

import type { FileNote, FileStatus, NoteRead } from "./types.ts";

const LIST_INDENT = "- ";

const STATE_MARKERS: Record<FileStatus["state"], string> = {
  unexplored: "?",
  stale: "!",
  check: "~",
  current: "",
};

/** The lists of a note in the order they render, with their headings. */
const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]> = [
  ["Consumes", "consumes"],
  ["Provides", "provides"],
  ["Invariants", "invariants"],
  ["State", "state"],
  ["Facts", "facts"],
];

/** The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. */
export function stateMarker(status: FileStatus): string {
  return STATE_MARKERS[status.state];
}

/** The note's text alone as lines: summary, entry, description, each non-empty list under its heading. */
export function noteLines(note: FileNote): string[] {
  const lines = [note.summary];
  if (note.entry !== undefined) lines.push(`Entry: ${note.entry}`);
  if (note.description !== "") lines.push("", ...note.description.split("\n"));
  for (const [heading, key] of NOTE_LISTS) {
    const items = note[key];
    if (items.length === 0) continue;
    lines.push("", `${heading}:`, ...items.map((item) => `${LIST_INDENT}${item}`));
  }
  return lines;
}

function stateReason(read: NoteRead): string {
  const { status, note } = read;
  switch (status.state) {
    case "unexplored":
      return "no note and no header comment";
    case "stale":
      return "the file changed since the note was written or confirmed";
    case "check":
      return `imported files changed since the note was confirmed: ${status.changedImports.join(", ")}`;
    case "current":
      return note === null ? "no note; the header comment describes the file" : "the note matches the file";
  }
}

function renderStatusLines(read: NoteRead): string[] {
  const marker = stateMarker(read.status);
  const stateLabel = marker === "" ? read.status.state : `${marker} ${read.status.state}`;
  const contentHash = read.contentHash === null ? "none, the file has no content" : `\`${read.contentHash}\``;
  return [`Status: ${stateLabel} — ${stateReason(read)}`, `Content hash: ${contentHash}`];
}

function renderNoteSection(read: NoteRead): string {
  const { note, summary } = read;
  if (note === null) {
    const headerSummary = summary === null ? [] : [`Header summary: ${summary}`];
    return ["## Note", "None written yet.", ...headerSummary].join("\n");
  }
  const versionLine = `Version \`${note.version}\` by ${note.author.role} ${note.author.id} at ${note.time}`;
  const carriedLines = read.carriedFrom === undefined ? [] : [`Carried from \`${read.carriedFrom}\`: the file moved; a confirm stores the note under its new path`];
  return ["## Note", versionLine, ...carriedLines, "", ...noteLines(note)].join("\n");
}

function renderPathList(heading: string, paths: string[]): string {
  const items = paths.length === 0 ? ["None."] : paths.map((path) => `${LIST_INDENT}${path}`);
  return [`## ${heading}`, ...items].join("\n");
}

/** One file read whole as markdown: path, state with reason, content hash, note, imports and importers. */
export function renderNote(read: NoteRead): string {
  const sections = [
    [`# ${read.path}`, ...renderStatusLines(read)].join("\n"),
    renderNoteSection(read),
    renderPathList("Imports", read.imports),
    renderPathList("Imported by", read.importedBy),
  ];
  return `${sections.join("\n\n")}\n`;
}

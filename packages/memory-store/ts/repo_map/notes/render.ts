/** Renders file notes as compact markdown for agents and people. */

import type { FileEntry, FileNote, FileStatus, NoteRead } from "./types.ts";

const LIST_INDENT = "- ";

/** What a file's entry says of its state and note. */
type NoteState = Pick<FileEntry, "status" | "note" | "carriedFrom">;

const STATE_MARKERS: Record<FileStatus["state"], string> = {
  unexplored: "?",
  stale: "!",
  check: "~",
  current: "",
};

/** The list parts of a note with their headings, in the order they are shown. */
export const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]> = [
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

/** The whole text of a note as lines, without its version or the file's state. */
export function noteLines(note: FileNote): string[] {
  const entryLines = note.entry === undefined ? [] : [`Entry: ${note.entry}`];
  return [note.summary, ...entryLines, ...detailLines(note)];
}

/** The description and the lists of a note, each after an empty line. */
function detailLines(note: FileNote): string[] {
  const lines = note.description === "" ? [] : ["", ...note.description.split("\n")];
  for (const [heading, key] of NOTE_LISTS) {
    const items = note[key];
    if (items.length === 0) continue;
    lines.push("", `${heading}:`, ...items.map((item) => `${LIST_INDENT}${item}`));
  }
  return lines;
}

function stateReason({ status, note }: NoteState): string {
  switch (status.state) {
    case "unexplored":
      return "no note and no header comment";
    case "stale":
      return "the note was written for other code than this file holds: an earlier state or another branch";
    case "check":
      return `imported files changed since the note was confirmed: ${status.changedImports.join(", ")}`;
    case "current":
      return note === null ? "no note; the header comment describes the file" : "the note matches the file";
  }
}

function statusLine(state: NoteState): string {
  const marker = stateMarker(state.status);
  const stateLabel = marker === "" ? state.status.state : `${marker} ${state.status.state}`;
  return `Status: ${stateLabel} — ${stateReason(state)}`;
}

function contentHashLine({ contentHash }: NoteRead): string {
  return `Content hash: ${contentHash === null ? "none, the file has no content" : `\`${contentHash}\``}`;
}

function renderNoteSection({ note, carriedFrom }: NoteState): string {
  if (note === null) return "## Note\nNone written yet.";
  const versionLine = `Version \`${note.version}\` by ${note.author.role} ${note.author.id} at ${note.time}`;
  const carriedLines = carriedFrom === undefined ? [] : [`Carried from \`${carriedFrom}\`: the file moved; a confirm stores the note under its new path`];
  return ["## Note", versionLine, ...carriedLines, ...detailLines(note)].join("\n");
}

function renderPathList(heading: string, paths: string[]): string {
  const items = paths.length === 0 ? ["None."] : paths.map((path) => `${LIST_INDENT}${path}`);
  return [`## ${heading}`, ...items].join("\n");
}

/** What is written about a file, for below a heading that shows path, summary and entry: state with reason, and note. */
export function renderWrittenNote(state: NoteState): string {
  return [statusLine(state), renderNoteSection(state)].join("\n\n");
}

/** `renderWrittenNote` with the content hash, the imports and the importers. */
export function renderNote(read: NoteRead): string {
  const sections = [
    [statusLine(read), contentHashLine(read)].join("\n"),
    renderNoteSection(read),
    renderPathList("Imports", read.imports),
    renderPathList("Imported by", read.importedBy),
  ];
  return sections.join("\n\n");
}

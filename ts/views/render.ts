/**
 * Renders the repository index and the map views as compact markdown for agents and people; pure, no I/O, never parsed.
 *
 * - Consumes the shapes of ts/views/types.ts; provides `renderRepositoryIndex` and `renderMapViews`
 * - Nested bullets like the module map (ts/module-map/render.ts): two spaces per level, ` — ` before the summary,
 *   a folder ends in `/`; no box-drawing characters, they cost tokens in every agent context
 * - Markers: files take `stateMarker` of ts/notes/render.ts; a directory shows `?` unexplored, `!` stale, none current
 * - A full view carries what its writer passes back: a file renders exactly as `renderNote`, a directory shows its
 *   overview's version, author, time and stale reasons
 * - Import information (directory imports, importers, per-name import and use counts) is left out of the text: agents
 *   ask for it exactly with ast-grep; the data keeps the fields and the human pages (ts/render/pages.ts) show them
 * - Interface rows follow a view's text as aligned lines (location, name, kind, one-line signature, description) under a heading in that view's style; a view without rows
 *   renders exactly as without the key, since the factory embeds this text
 * - `interfaceLocation` is the one location text of a row, the rendered pages (ts/render/pages.ts) use it too
 */

import { renderNote, stateMarker } from "../notes/render.ts";
import type { FileInterface } from "../notes/types.ts";
import type { DirectoryPath, Overview, StaleReason } from "../types.ts";
import type {
  DirectoryFull,
  DirectoryMapView,
  DirectoryState,
  FileMapView,
  IndexDirectory,
  IndexFile,
  MapViewEntry,
  RepositoryIndex,
} from "./types.ts";

const INDENT_UNIT = "  ";
const SEPARATOR = " — ";
const ROOT_TITLE = "(repository root)";
const ROOT_DIRECTORY = "";

const DIRECTORY_MARKERS: Record<DirectoryState, string> = {
  unexplored: "?",
  stale: "!",
  current: "",
};

/** `name — marker summary`, leaving out the parts that are empty. */
function labelled(name: string, marker: string, summary: string | null): string {
  const description = [marker, summary ?? ""].filter((part) => part !== "").join(" ");
  return description === "" ? name : `${name}${SEPARATOR}${description}`;
}

function lastSegment(path: string): string {
  return path.split("/").pop() ?? path;
}

function depthOf(directory: DirectoryPath): number {
  return directory === ROOT_DIRECTORY ? 0 : directory.split("/").length;
}

function directoryName(directory: DirectoryPath): string {
  return directory === ROOT_DIRECTORY ? ROOT_TITLE : `${directory}/`;
}

function fileLabel(name: string, file: IndexFile): string {
  const line = labelled(name, stateMarker(file.status), file.summary);
  return file.entry === undefined ? line : `${line} (entry: ${file.entry})`;
}

function directoryLabel(name: string, directory: IndexDirectory): string {
  return labelled(name, DIRECTORY_MARKERS[directory.state], directory.summary);
}

function indexLines(directory: IndexDirectory): string[] {
  const depth = depthOf(directory.path);
  const name = directory.path === ROOT_DIRECTORY ? ROOT_TITLE : `${lastSegment(directory.path)}/`;
  const fileIndentation = INDENT_UNIT.repeat(depth + 1);
  const fileLines = (directory.files ?? []).map((file) => `${fileIndentation}- ${fileLabel(lastSegment(file.path), file)}`);
  return [`${INDENT_UNIT.repeat(depth)}- ${directoryLabel(name, directory)}`, ...fileLines];
}

/** Order paths segment by segment, so a directory is followed by its descendants before any sibling. */
function comparePathSegments(left: DirectoryPath, right: DirectoryPath): number {
  const leftSegments = left === ROOT_DIRECTORY ? [] : left.split("/");
  const rightSegments = right === ROOT_DIRECTORY ? [] : right.split("/");
  for (let position = 0; position < Math.min(leftSegments.length, rightSegments.length); position++) {
    const leftSegment = leftSegments[position]!;
    const rightSegment = rightSegments[position]!;
    if (leftSegment !== rightSegment) return leftSegment < rightSegment ? -1 : 1;
  }
  return leftSegments.length - rightSegments.length;
}

/** The index as a tree: the root first, each directory under its parent, its own files right below it. */
export function renderRepositoryIndex(index: RepositoryIndex): string {
  const parentFirst = [...index.directories].sort((left, right) => comparePathSegments(left.path, right.path));
  return `${parentFirst.flatMap(indexLines).join("\n")}\n`;
}

const COLUMN_GAP = "  ";
const WHITESPACE = /\s+/g;

/** Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts. */
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string {
  if (row.line === null) return row.path;
  const isMultiLine = row.endLine !== null && row.endLine > row.line;
  return isMultiLine ? `${row.path}:${row.line}-${row.endLine}` : `${row.path}:${row.line}`;
}

function interfaceCells(row: FileInterface): string[] {
  const oneLineSignature = row.signature.replace(WHITESPACE, " ").trim();
  return [interfaceLocation(row), row.name, row.kind, oneLineSignature, row.description];
}

/** One line per row, every cell but the last padded to its column's widest cell; no trailing space. */
function alignedLines(rows: readonly string[][]): string[] {
  const columnWidths = rows[0]!.map((_, column) => Math.max(...rows.map((cells) => cells[column]!.length)));
  return rows.map((cells) => cells.map((cell, column) => cell.padEnd(columnWidths[column]!)).join(COLUMN_GAP).trimEnd());
}

/** The heading and the aligned rows after a blank line; nothing without rows, so such a view renders as before. */
function interfaceSection(heading: string, interfaces: readonly FileInterface[] = []): string[] {
  return interfaces.length === 0 ? [] : ["", heading, ...alignedLines(interfaces.map(interfaceCells))];
}

function renderFileView(view: FileMapView): string {
  const lines = view.full !== undefined ? [renderNote(view.full).trimEnd()] : fileViewLines(view);
  lines.push(...interfaceSection("## Interfaces", view.interfaces));
  return lines.join("\n");
}

function fileViewLines(view: FileMapView): string[] {
  const lines = [`# ${fileLabel(view.path, view)}`];
  if (view.description !== undefined) lines.push(view.description === null ? "No note." : view.description);
  return lines;
}

function staleItem(reason: StaleReason): string {
  return `${reason.kind.replaceAll("_", " ")}: ${reason.path}`;
}

/** A heading with its bullet lines; nothing for an empty list. */
function listSection(heading: string, items: string[]): string[] {
  return items.length === 0 ? [] : ["", `${heading}:`, ...items.map((item) => `- ${item}`)];
}

function overviewLines(overview: Overview | null): string[] {
  if (overview === null) return ["No overview."];
  const { version, author, time, stale, parts } = overview;
  const versionLine = `Version \`${version}\` by ${author.role} ${author.id} at ${time}`;
  const staleLines = stale.length === 0 ? [] : ["Stale:", ...stale.map((reason) => `- ${staleItem(reason)}`)];
  return [
    versionLine,
    ...staleLines,
    ...(parts.description === "" ? [] : ["", parts.description]),
    ...listSection("Boundaries", parts.boundaries),
  ];
}

function directoryFullLines(full: DirectoryFull): string[] {
  return [
    ...overviewLines(full.overview),
    ...listSection("Subdirectories", full.subdirectories.map((child) => directoryLabel(`${child.path}/`, child))),
    ...listSection("Files", full.files.map((file) => fileLabel(file.path, file))),
    ...listSection("Entry points", full.entryPoints),
  ];
}

function renderDirectoryView(view: DirectoryMapView): string {
  const lines = [`# ${directoryLabel(directoryName(view.path), view)}`];
  if (view.full !== undefined) lines.push(...directoryFullLines(view.full));
  else if (view.description !== undefined) lines.push(view.description ?? "No overview.");
  lines.push(...interfaceSection("Interfaces:", view.interfaces));
  return lines.join("\n");
}

function renderEntry(entry: MapViewEntry): string {
  switch (entry.kind) {
    case "file":
      return renderFileView(entry);
    case "directory":
      return renderDirectoryView(entry);
    case "unknown":
      return `# ${entry.path}${SEPARATOR}unknown: no such directory or file in the map`;
  }
}

/** Each entry in order, separated by a blank line; each shows exactly what its detail level holds. */
export function renderMapViews(entries: MapViewEntry[]): string {
  return `${entries.map(renderEntry).join("\n\n")}\n`;
}

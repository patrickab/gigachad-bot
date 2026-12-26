/**
 * Renders the repository index and the map views as compact markdown for agents and people; pure, no I/O, never parsed.
 *
 * - Consumes the shapes of ts/views/types.ts; provides `renderRepositoryIndex`, `renderMapViews` and `renderOverview`,
 *   the answer to a writer whose base version is outdated
 * - The index renders through memory-store's `renderTree` (contract memory-store-tree-sync-log), like the module map:
 *   this file decides only the order, the root title, the `/` of a folder label and each line's descriptor; every
 *   tree node gets one leading segment more, so the root line sits one level above the top-level entries
 * - A file's entry suffix ends its line: after the descriptor, or after the name when marker and summary are empty
 * - Markers: files take `stateMarker` of ts/notes/render.ts; a directory shows `?` unexplored, `!` stale, none current
 * - A full view carries what its writer passes back: a file renders exactly as `renderNote`, a directory shows its
 *   overview's version, author, time and stale reasons
 * - Import information (directory imports, importers, per-name import and use counts) is left out of the text: agents
 *   ask for it exactly with ast-grep; the data keeps the fields and the human pages (ts/render/pages.ts) show them
 * - Interface rows follow a view's text as aligned lines (location, name, kind, one-line signature, description) under a heading in that view's style; a view without rows
 *   renders exactly as without the key, since the factory embeds this text
 * - `interfaceLocation` is the one location text of a row, the rendered pages (ts/render/pages.ts) use it too
 */

import { type TreeNode, renderTree } from "../../plugin-kit.ts";
import { renderNote, stateMarker } from "../notes/render.ts";
import type { FileInterface } from "../notes/types.ts";
import { changeRowLine } from "../pages/page.ts";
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

const SEPARATOR = " — ";
const ROOT_TITLE = "(repository root)";
const ROOT_DIRECTORY = "";
/** The index tree's top node: renderTree has no empty path for the root directory. */
const ROOT_SEGMENT = "root";

const DIRECTORY_MARKERS: Record<DirectoryState, string> = {
  unexplored: "?",
  stale: "!",
  current: "",
};

/** `marker summary`, leaving out the parts that are empty. */
function descriptorOf(marker: string, summary: string | null): string {
  return [marker, summary ?? ""].filter((part) => part !== "").join(" ");
}

function fileDescriptor(file: IndexFile): string {
  return descriptorOf(stateMarker(file.status), file.summary);
}

function directoryDescriptor(directory: IndexDirectory): string {
  return descriptorOf(DIRECTORY_MARKERS[directory.state], directory.summary);
}

function entrySuffix(file: IndexFile): string {
  return file.entry === undefined ? "" : ` (entry: ${file.entry})`;
}

/** `name — descriptor`, the name alone for an empty descriptor. */
function labelled(name: string, descriptor: string): string {
  return descriptor === "" ? name : `${name}${SEPARATOR}${descriptor}`;
}

function fileLabel(name: string, file: IndexFile): string {
  return `${labelled(name, fileDescriptor(file))}${entrySuffix(file)}`;
}

function directoryLabel(name: string, directory: IndexDirectory): string {
  return labelled(name, directoryDescriptor(directory));
}

function lastSegment(path: string): string {
  return path.split("/").pop() ?? path;
}

function directoryName(directory: DirectoryPath): string {
  return directory === ROOT_DIRECTORY ? ROOT_TITLE : `${directory}/`;
}

function treePath(path: string): string {
  return path === ROOT_DIRECTORY ? ROOT_SEGMENT : `${ROOT_SEGMENT}/${path}`;
}

function fileNode(file: IndexFile): TreeNode {
  const path = treePath(file.path);
  const name = lastSegment(file.path);
  const descriptor = fileDescriptor(file);
  if (descriptor === "") return { path, label: `${name}${entrySuffix(file)}` };
  return { path, label: name, descriptor: `${descriptor}${entrySuffix(file)}` };
}

function indexNodes(directory: IndexDirectory): TreeNode[] {
  const label = directory.path === ROOT_DIRECTORY ? ROOT_TITLE : `${lastSegment(directory.path)}/`;
  const directoryNode = { path: treePath(directory.path), label, descriptor: directoryDescriptor(directory) };
  return [directoryNode, ...(directory.files ?? []).map(fileNode)];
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
  return renderTree(parentFirst.flatMap(indexNodes));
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
    ...listSection("Where to change", parts.whereToChange.map(changeRowLine)),
  ];
}

/** A directory's whole overview under its name and summary line. */
export function renderOverview(directory: DirectoryPath, overview: Overview): string {
  const title = `# ${labelled(directoryName(directory), overview.parts.summary ?? "")}`;
  return `${[title, ...overviewLines(overview)].join("\n")}\n`;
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

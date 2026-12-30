/**
 * Renders the repository index, map views, overviews and file usages as compact markdown for agents and people. A view
 * shows what it holds, whatever its level; a line that names a directory shows its folder ID, except in an overview alone.
 */

import { type TreeNode, renderTree } from "../../plugin-kit.ts";
import { renderNote, renderWrittenNote, stateMarker } from "../notes/render.ts";
import type { FileInterface } from "../notes/types.ts";
import { isTestFile } from "../module-map/tree.ts";
import { changeRowLine } from "../pages/page.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import type { DirectoryPath, Overview, StaleReason } from "../types.ts";
import type { ExportUsage, FileUsage } from "../usage.ts";
import type {
  DirectoryFull,
  DirectoryMapView,
  DirectoryReference,
  DirectoryState,
  FileMapView,
  IndexDirectory,
  IndexFile,
  MapViewEntry,
  RepositoryIndex,
  TestDirectoryFile,
  TestDirectoryView,
  TestFileView,
} from "./types.ts";

const SEPARATOR = " — ";
const ROOT_TITLE = "(repository root)";

const DIRECTORY_MARKERS: Record<DirectoryState, string> = {
  unexplored: "?",
  stale: "!",
  current: "",
};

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

function labelled(name: string, descriptor: string): string {
  return descriptor === "" ? name : `${name}${SEPARATOR}${descriptor}`;
}

function fileLabel(name: string, file: IndexFile): string {
  return `${labelled(name, fileDescriptor(file))}${entrySuffix(file)}`;
}

const withId = (name: string, id: string): string => `${name} [${id}]`;

function directoryLabel(directory: IndexDirectory): string {
  return labelled(directoryAddress(directory), directoryDescriptor(directory));
}

function lastSegment(path: string): string {
  return path.split("/").pop() ?? path;
}

function directoryName(directory: DirectoryPath): string {
  return directory === ROOT_DIRECTORY ? ROOT_TITLE : `${directory}/`;
}

function directoryAddress({ path, id }: DirectoryReference): string {
  return withId(directoryName(path), id);
}

/** `path` relative to the directory `top`, "" for `top` itself. */
function pathBelow(top: DirectoryPath, path: string): string {
  if (path === top) return "";
  return top === ROOT_DIRECTORY ? path : path.slice(top.length + 1);
}

function fileNode(file: IndexFile, top: DirectoryPath): TreeNode {
  const path = pathBelow(top, file.path);
  const name = lastSegment(file.path);
  const descriptor = fileDescriptor(file);
  if (descriptor === "") return { path, label: `${name}${entrySuffix(file)}` };
  return { path, label: name, descriptor: `${descriptor}${entrySuffix(file)}` };
}

function indexNodes(directory: IndexDirectory, top: DirectoryPath): TreeNode[] {
  const name = directory.path === top ? directoryName(top) : `${lastSegment(directory.path)}/`;
  const directoryNode = { path: pathBelow(top, directory.path), label: withId(name, directory.id), descriptor: directoryDescriptor(directory) };
  return [directoryNode, ...(directory.files ?? []).map((file) => fileNode(file, top))];
}

/** Orders a directory and its descendants before its siblings. */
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

/** The index as a tree below the root, or below the directory a subtree starts at, named by its full path. */
export function renderRepositoryIndex(index: RepositoryIndex): string {
  const parentFirst = [...index.directories].sort((left, right) => comparePathSegments(left.path, right.path));
  const top = parentFirst[0]?.path ?? ROOT_DIRECTORY;
  return renderTree(parentFirst.flatMap((directory) => indexNodes(directory, top)));
}

const COLUMN_GAP = "  ";
const WHITESPACE = /\s+/g;

/** `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line. */
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string {
  if (row.line === null) return row.path;
  const isMultiLine = row.endLine !== null && row.endLine > row.line;
  return isMultiLine ? `${row.path}:${row.line}-${row.endLine}` : `${row.path}:${row.line}`;
}

function interfaceCells(row: FileInterface): string[] {
  const oneLineSignature = row.signature.replace(WHITESPACE, " ").trim();
  return [interfaceLocation(row), row.name, row.kind, oneLineSignature, row.description];
}

// Not aligned: agents read these views, and padding is wasted text
const rowLines = (rows: readonly string[][]): string[] => rows.map((cells) => cells.join(COLUMN_GAP).trimEnd());

function interfaceSection(heading: string, interfaces: readonly FileInterface[] = []): string[] {
  return interfaces.length === 0 ? [] : ["", heading, ...rowLines(interfaces.map(interfaceCells))];
}

function renderFileView(view: FileMapView): string {
  const heading = `# ${fileLabel(withId(view.path, view.directoryId), view)}`;
  return [heading, ...fileTextLines(view), ...interfaceSection("## Interfaces", view.interfaces)].join("\n");
}

function fileTextLines({ full, status, note, carriedFrom }: FileMapView): string[] {
  if (full !== undefined) return [renderNote(full)];
  return note === undefined ? [] : [renderWrittenNote({ status, note, carriedFrom })];
}

function staleItem(reason: StaleReason): string {
  return `${reason.kind.replaceAll("_", " ")}: ${reason.path}`;
}

function listSection(heading: string, items: string[]): string[] {
  return items.length === 0 ? [] : ["", `${heading}:`, ...items.map((item) => `- ${item}`)];
}

function overviewLines(overview: Overview | null): string[] {
  if (overview === null) return ["No overview."];
  const { version, author, time, stale, parts, carriedFrom } = overview;
  const versionLine = `Version \`${version}\` by ${author.role} ${author.id} at ${time}`;
  const carriedLines = carriedFrom === undefined ? [] : [`Carried from \`${carriedFrom}\`: the directory was renamed; a confirm stores the overview under its new path`];
  const staleLines = stale.length === 0 ? [] : ["Stale, written for other code (an earlier state or another branch). This tree differs from it in:", ...stale.map((reason) => `- ${staleItem(reason)}`)];
  return [
    versionLine,
    ...carriedLines,
    ...staleLines,
    ...(parts.description === "" ? [] : ["", parts.description]),
    ...listSection("Boundaries", parts.boundaries),
    ...listSection("Where to change", parts.whereToChange.map(changeRowLine)),
  ];
}

export function renderOverview(directory: DirectoryPath, overview: Overview): string {
  const title = `# ${labelled(directoryName(directory), overview.parts.summary)}`;
  return `${[title, ...overviewLines(overview)].join("\n")}\n`;
}

const fileRows = (files: readonly IndexFile[]): string[] => files.map((file) => fileLabel(file.path, file));

function directoryFullLines(full: DirectoryFull, testDirectories: readonly DirectoryReference[] = []): string[] {
  return [
    ...overviewLines(full.overview),
    ...listSection("Subdirectories", full.subdirectories.map(directoryLabel)),
    ...listSection("Files", fileRows(full.files)),
    ...listSection("Test directories (left out of the map by rule, without notes)", testDirectories.map(directoryAddress)),
    ...listSection("Entry points", full.entryPoints),
    ...listSection("Imports from", full.importsFrom.map(directoryAddress)),
    ...listSection("Imported by", full.importedBy.map(directoryAddress)),
  ];
}

function directoryTextLines({ full, overview, files = [], testDirectories }: DirectoryMapView): string[] {
  if (full !== undefined) return directoryFullLines(full, testDirectories);
  if (overview === undefined) return fileRows(files).map((row) => `- ${row}`);
  return [...overviewLines(overview), ...listSection("Files", fileRows(files))];
}

function renderDirectoryView(view: DirectoryMapView): string {
  return [`# ${directoryLabel(view)}`, ...directoryTextLines(view), ...interfaceSection("Interfaces:", view.interfaces)].join("\n");
}

function testFileLabel(file: TestDirectoryFile): string {
  return labelled(file.path, file.summary ?? "");
}

function renderTestFileView(view: TestFileView): string {
  const heading = `# ${labelled(withId(view.path, view.directoryId), view.summary ?? "")}`;
  return [heading, "Test file: the map leaves tests out by rule, so it holds no note of it."].join("\n");
}

function renderTestDirectoryView(view: TestDirectoryView): string {
  return [
    `# ${directoryAddress(view)}`,
    "Test directory: the map leaves tests out by rule, so it holds no overview or notes of them.",
    ...listSection("Shared helpers", view.helpers.map(testFileLabel)),
    "",
    `Test files in it and below: ${view.testFileCount}`,
    ...listSection("Test files directly in it", (view.testFiles ?? []).map(testFileLabel)),
  ].join("\n");
}

function renderEntry(entry: MapViewEntry): string {
  switch (entry.kind) {
    case "file":
      return renderFileView(entry);
    case "directory":
      return renderDirectoryView(entry);
    case "test-file":
      return renderTestFileView(entry);
    case "test-directory":
      return renderTestDirectoryView(entry);
    case "unknown":
      return `# ${entry.path}${SEPARATOR}unknown: no such directory or file in the map`;
  }
}

export function renderMapViews(entries: MapViewEntry[]): string {
  return `${entries.map(renderEntry).join("\n\n")}\n`;
}

const USAGE_LIMITS =
  "Read from the imports of other files: a use inside the file itself, by a dynamic path, a mocked module path or a name sent across a wire or process does not show.";

function pathList(paths: readonly string[]): string {
  return paths.length === 0 ? "none found" : paths.join(", ");
}

/** One block for the exports that share their users and the files handing them on. */
function exportUsageLines(exports: readonly ExportUsage[]): string[] {
  const names = exports.map(({ row }) => (row.line === null ? row.name : `${row.name}:${row.line}`));
  const { usedBy, handedOnBy } = exports[0]!;
  const lines = [
    names.join(", "),
    `  production: ${pathList(usedBy.filter((user) => !isTestFile(user)))}`,
    `  tests: ${pathList(usedBy.filter(isTestFile))}`,
  ];
  if (handedOnBy.length > 0) lines.push(`  handed on by: ${pathList(handedOnBy)}`);
  return lines;
}

function renderFileUsage(usage: FileUsage): string {
  const { path, importedBy, exports, wholeFileImportedBy, tests, indirectTestCount } = usage;
  const lines = [`# ${path}`];
  if (wholeFileImportedBy.length > 0) {
    lines.push(`Imported whole by ${pathList(wholeFileImportedBy)}: any export may be used there.`);
  }
  const exportsByUsers = Map.groupBy(exports, ({ usedBy, handedOnBy }) => JSON.stringify([usedBy, handedOnBy]));
  // Without export rows, as for a JSON file, the file's importers are the only users to name
  const noExportLine = importedBy.length === 0 ? "No export found." : `No export found. Imported by: ${pathList(importedBy)}`;
  lines.push(...(exports.length === 0 ? [noExportLine] : [...exportsByUsers.values()].flatMap(exportUsageLines)));
  lines.push(`Tests that load it: ${pathList(tests)}`);
  if (indirectTestCount > 0) {
    lines.push(`Further tests that load it only through other files: ${indirectTestCount} (\`repo-map affected-tests . ${path}\` lists them all)`);
  }
  return lines.join("\n");
}

/** The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree. */
export function renderFileUsages(paths: readonly string[], usages: ReadonlyMap<string, FileUsage>): string {
  const blocks = paths.map((path) => {
    const usage = usages.get(path);
    return usage === undefined ? `# ${path}\nNot a source file of the tree.` : renderFileUsage(usage);
  });
  return `${[USAGE_LIMITS, ...blocks].join("\n\n")}\n`;
}

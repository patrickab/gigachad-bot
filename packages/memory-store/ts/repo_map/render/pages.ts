/**
 * Builds the markdown pages of a repository's map: `module-map.md` for the root, `map/<path>.md` for every other
 * directory and file. The same map gives the same bytes: pages carry no version, time, staleness or absolute path.
 */
import { posix } from "node:path";
import { languageOf } from "../analysis/index.ts";
import { noteLines } from "../notes/render.ts";
import type { FileInterface, FileView, RepositorySnapshot } from "../notes/types.ts";
import type { DirectoryPath } from "../types.ts";
import { changeRowLine } from "../pages/page.ts";
import { interfaceLocation } from "../views/render.ts";
import type { DirectoryFull, DirectoryMapView, IndexDirectory, IndexFile } from "../views/types.ts";
import { directoryMapViewOf, interfacesOfFile, repositoryIndexOf } from "../views/views.ts";

const MODULE_MAP_PAGE = "module-map.md";
const PAGES_DIRECTORY = "map";
const ROOT_DIRECTORY = "";
const UNEXPLORED_MARKER = "?";
/** Stands for the root in the tree and in links. */
const ROOT_DISPLAY_PATH = ".";
const SUMMARY_SEPARATOR = " — ";
const TREE_SUMMARY_COLUMN_CAP = 50;
const TREE_SUMMARY_GAP = "  ";
const CODE_FENCE = "```";
const DOCUMENTATION_LINE_CAP = 40;
const INTERFACE_TABLE_HEADER = [
  "| Name | Kind | Imported by (files) | Uses | Description | Location |",
  "| --- | --- | --- | --- | --- | --- |",
];
const INTERFACE_ANCHOR_PREFIX = "interface-";
const CONTENTS_TABLE_HEADER = { name: "Name", line: "Description" };
const TRAILING_PUNCTUATION = /\p{P}+$/u;
const WHITESPACE = /\s+/g;

interface TreeLine {
  /** Branch characters and name. */
  namePart: string;
  label: string | null;
}

interface TreeNode {
  path: string;
  name: string;
  isDirectory: boolean;
  label: string | null;
}

interface ContentsRow {
  sortName: string;
  name: string;
  line: string;
}

type FullDirectoryView = DirectoryMapView & { full: DirectoryFull };

interface MapContext {
  snapshot: RepositorySnapshot;
  childrenByDirectory: ReadonlyMap<DirectoryPath, TreeNode[]>;
  /** Sorted by path. */
  indexFiles: IndexFile[];
  directoryPaths: ReadonlySet<DirectoryPath>;
  filePaths: ReadonlySet<string>;
  /** `interfaceKey` of every interface row. */
  interfaceKeys: ReadonlySet<string>;
}

/** Each page's text by its POSIX path relative to the output directory. */
export function renderedPagesOf(snapshot: RepositorySnapshot): Map<string, string> {
  const context = mapContextOf(snapshot);
  const pages = new Map<string, string>();
  for (const directory of snapshot.directories) {
    pages.set(directoryPagePath(directory.path), directoryPage(context, directory.path));
  }
  for (const file of snapshot.files) pages.set(filePagePath(file.path), filePage(context, file));
  return pages;
}

function mapContextOf(snapshot: RepositorySnapshot): MapContext {
  const index = repositoryIndexOf(snapshot, { files: true });
  return {
    snapshot,
    childrenByDirectory: childrenByDirectoryOf(index.directories),
    indexFiles: index.directories.flatMap((directory) => directory.files ?? []).sort(byPath),
    directoryPaths: new Set(snapshot.directories.map((directory) => directory.path)),
    filePaths: new Set(snapshot.files.map((file) => file.path)),
    interfaceKeys: new Set(snapshot.interfaces.map((row) => interfaceKey(row.path, row.name))),
  };
}

function directoryPage(context: MapContext, directory: DirectoryPath): string {
  const view = directoryMapViewOf(context.snapshot, directory, "full");
  if (view.kind !== "directory" || view.full === undefined) throw new Error(`No full view of the snapshot's directory "${directory}"`);
  const fullView: FullDirectoryView = { ...view, full: view.full };
  return directory === ROOT_DIRECTORY ? moduleMapPage(context, fullView) : subdirectoryPage(context, fullView);
}

function moduleMapPage(context: MapContext, root: FullDirectoryView): string {
  const page = MODULE_MAP_PAGE;
  const ownPages = [...root.full.subdirectories.map((child) => child.path), ...root.full.files.map((file) => file.path)];
  return pageText([
    ["# Module map"],
    ...overviewBlocks(root),
    ["## Tree", ...treeBlock(context)],
    linkSection("Entry points", entryPointLines(context, page, context.indexFiles)),
    linkSection("Pages", ownPages.sort(compareCodeUnits).map((path) => pathLink(context, page, path))),
  ]);
}

function subdirectoryPage(context: MapContext, view: FullDirectoryView): string {
  const page = directoryPagePath(view.path);
  const { full } = view;
  return pageText([
    [`# ${codeSpan(view.path)}`],
    ...overviewBlocks(view),
    linkSection("Parent", [pathLink(context, page, parentDirectoryOf(view.path))]),
    contentsSection(context, page, full),
    linkSection("Entry points", entryPointLines(context, page, full.files)),
    linkSection("Imports from", full.importsFrom.map((path) => pathLink(context, page, path))),
    linkSection("Imported by", full.importedBy.map((path) => pathLink(context, page, path))),
    interfacesSection(context, page, view.interfaces ?? [], false),
  ]);
}

function filePage(context: MapContext, file: FileView): string {
  const page = filePagePath(file.path);
  const { note } = file;
  const shownNote = note !== null && !descriptionAdds(note.description, note.summary) ? { ...note, description: "" } : note;
  const noteBlock = shownNote === null ? [file.summary ?? UNEXPLORED_MARKER] : noteLines(shownNote);
  return pageText([
    [`# ${codeSpan(file.path)}`],
    noteBlock,
    linkSection("Directory", [pathLink(context, page, parentDirectoryOf(file.path))]),
    linkSection("Imports", file.imports.map((path) => pathLink(context, page, path))),
    linkSection("Imported by", file.importedBy.map((path) => pathLink(context, page, path))),
    interfacesSection(context, page, interfacesOfFile(context.snapshot.interfaces, file.path), true),
  ]);
}

function overviewBlocks(view: FullDirectoryView): string[][] {
  const { overview } = view.full;
  if (overview === null) return [[UNEXPLORED_MARKER]];
  const { summary, description, boundaries, whereToChange } = overview.parts;
  // The view's one line of free prose is its first paragraph, which the whole text already holds
  const isFreeProse = summary === null;
  const oneLineBlock = isFreeProse || view.summary === null ? [] : [[view.summary]];
  const isDescriptionShown = isFreeProse ? description.trim() !== "" : descriptionAdds(description, view.summary);
  const descriptionBlock = isDescriptionShown ? [[description]] : [];
  const boundariesBlock = boundaries.length === 0 ? [] : [["## Boundaries", "", ...boundaries.map((line) => `- ${line}`)]];
  const whereToChangeBlock = whereToChange.length === 0 ? [] : [["## Where to change", "", ...whereToChange.map((row) => `- ${changeRowLine(row)}`)]];
  return [...oneLineBlock, ...descriptionBlock, ...boundariesBlock, ...whereToChangeBlock];
}

/** Differences in case, whitespace and trailing punctuation add nothing. */
function descriptionAdds(description: string, oneLine: string | null): boolean {
  if (description.trim() === "") return false;
  return oneLine === null || comparableText(description) !== comparableText(oneLine);
}

function comparableText(text: string): string {
  return text.replace(WHITESPACE, "").replace(TRAILING_PUNCTUATION, "").toLowerCase();
}

function contentsSection(context: MapContext, page: string, full: DirectoryFull): string[] {
  const directoryRows = full.subdirectories.map((child) => contentsRow(context, page, child.path, `${nameOf(child.path)}/`, child.summary));
  const fileRows = full.files.map((file) => contentsRow(context, page, file.path, nameOf(file.path), file.summary));
  const rows = [...directoryRows.sort(byNameCell), ...fileRows.sort(byNameCell)];
  if (rows.length === 0) return [];
  const header = CONTENTS_TABLE_HEADER;
  const nameWidth = Math.max(...[header, ...rows].map((row) => displayWidth(row.name)));
  const separator = { name: "-".repeat(nameWidth), line: "---" };
  const tableLines = [header, separator, ...rows].map((row) => `| ${padEnd(row.name, nameWidth)} | ${row.line} |`);
  return ["## Contents", "", ...tableLines];
}

function contentsRow(context: MapContext, page: string, path: string, name: string, oneLine: string | null): ContentsRow {
  const nameSpan = tableCodeSpan(name);
  const targetPage = pagePathOf(context, path);
  const linkedName = targetPage === null ? nameSpan : `[${nameSpan}](${relativeLink(page, targetPage)})`;
  return { sortName: name, name: linkedName, line: tableText(oneLine ?? UNEXPLORED_MARKER) };
}

function byNameCell(left: ContentsRow, right: ContentsRow): number {
  return compareCodeUnits(left.sortName, right.sortName);
}

/** `text` padded with spaces to `width` code points. */
function padEnd(text: string, width: number): string {
  return `${text}${" ".repeat(width - displayWidth(text))}`;
}

function entryPointLines(context: MapContext, page: string, files: readonly IndexFile[]): string[] {
  return files.flatMap((file) => (file.entry === undefined ? [] : [`${pathLink(context, page, file.path)}${SUMMARY_SEPARATOR}${file.entry}`]));
}

function linkSection(heading: string, lines: readonly string[]): string[] {
  if (lines.length === 0) return [];
  return [`## ${heading}`, "", ...lines.map((line) => `- ${line}`)];
}

// Anchors stand on file pages only: a name is unique within one file, not within a directory
function interfacesSection(context: MapContext, page: string, rows: readonly FileInterface[], isFilePage: boolean): string[] {
  if (rows.length === 0) return [];
  const tableLines = rows.map((row) => interfaceTableRow(context, page, row));
  const entries = rows.flatMap((row) => ["", ...interfaceEntry(context, page, row, isFilePage)]);
  return ["## Interfaces", "", ...INTERFACE_TABLE_HEADER, ...tableLines, ...entries];
}

function interfaceTableRow(context: MapContext, page: string, row: FileInterface): string {
  const nameSpan = tableCodeSpan(row.name);
  const entryLink = interfaceEntryLink(context, page, row);
  const name = entryLink === null ? nameSpan : `[${nameSpan}](${entryLink})`;
  const cells = [name, row.kind, `×${row.importedBy.length}`, `×${row.useCount}`, tableText(row.description), tableCodeSpan(interfaceLocation(row))];
  return `| ${cells.join(" | ")} |`;
}

/** To the row's entry, for a followed re-export the defining file's; to the page alone when there is no entry. */
function interfaceEntryLink(context: MapContext, page: string, row: FileInterface): string | null {
  const entryPath = row.definedIn ?? row.path;
  const entryName = row.definedIn === undefined ? row.name : row.definedAs;
  const targetPage = pagePathOf(context, entryPath);
  if (targetPage === null) return null;
  const hasEntry = entryName !== undefined && context.interfaceKeys.has(interfaceKey(entryPath, entryName));
  const pageLink = targetPage === page ? "" : relativeLink(page, targetPage);
  if (!hasEntry) return pageLink === "" ? null : pageLink;
  return `${pageLink}#${interfaceAnchor(entryName)}`;
}

function definedInLink(context: MapContext, page: string, row: FileInterface, definedIn: string): string {
  const entryLink = interfaceEntryLink(context, page, row);
  const text = codeSpan(displayPath(context, definedIn));
  return entryLink === null ? text : `[${text}](${entryLink})`;
}

function interfaceAnchor(name: string): string {
  return `${INTERFACE_ANCHOR_PREFIX}${name}`;
}

function interfaceKey(path: string, name: string): string {
  return `${path}\n${name}`;
}

function interfaceEntry(context: MapContext, page: string, row: FileInterface, isFilePage: boolean): string[] {
  const anchorLines = isFilePage ? [`<a id="${interfaceAnchor(row.name)}"></a>`, ""] : [];
  const counts = `×${row.importedBy.length} files · ×${row.useCount} uses`;
  const nameLine = `**${codeSpan(row.name)}** · ${codeSpan(interfaceLocation(row))} · ${row.kind} · ${counts}`;
  const definedInLines = row.definedIn === undefined ? [] : ["", `Defined in ${definedInLink(context, page, row, row.definedIn)}`];
  const signatureLines = row.signature === "" ? [] : ["", `${CODE_FENCE}${languageTagOf(row.path)}`, row.signature, CODE_FENCE];
  const documentationLines = row.documentation === "" ? [] : ["", ...cappedDocumentation(row.documentation)];
  return [...anchorLines, nameLine, ...definedInLines, ...signatureLines, ...documentationLines];
}

function cappedDocumentation(documentation: string): string[] {
  const lines = documentation.split("\n");
  if (lines.length <= DOCUMENTATION_LINE_CAP) return lines;
  const omittedLineCount = lines.length - DOCUMENTATION_LINE_CAP;
  return [...lines.slice(0, DOCUMENTATION_LINE_CAP), "", `… ${omittedLineCount} more lines in the source`];
}

function languageTagOf(path: string): string {
  const support = languageOf(path);
  if (!support.grammar) throw new Error(`No language tag for the signatures of "${path}": only files of a language with a grammar offer interfaces`);
  return support.codeFence;
}

// A code span shows `<` as text already
function tableCodeSpan(text: string): string {
  return codeSpan(text.replace(/\|/g, "\\|"));
}

function tableText(text: string): string {
  return text.replace(/\|/g, "\\|").replace(/</g, "&lt;");
}

function pageText(blocks: readonly string[][]): string {
  const presentBlocks = blocks.filter((block) => block.length > 0);
  return `${presentBlocks.map((block) => block.join("\n")).join("\n\n")}\n`;
}

function treeBlock(context: MapContext): string[] {
  return ["", "```text", ROOT_DISPLAY_PATH, ...alignedTreeLines(subtreeLines(context, ROOT_DIRECTORY, "")), "```"];
}

function alignedTreeLines(lines: readonly TreeLine[]): string[] {
  const widestNamePart = Math.max(0, ...lines.map((line) => displayWidth(line.namePart)));
  const summaryColumn = Math.min(widestNamePart + TREE_SUMMARY_GAP.length, TREE_SUMMARY_COLUMN_CAP);
  return lines.map(({ namePart, label }) => {
    if (label === null) return namePart;
    const gapWidth = Math.max(summaryColumn - displayWidth(namePart), TREE_SUMMARY_GAP.length);
    return `${namePart}${" ".repeat(gapWidth)}${label}`;
  });
}

// Code points, so a box-drawing character counts one
function displayWidth(text: string): number {
  return [...text].length;
}

function subtreeLines(context: MapContext, directory: DirectoryPath, prefix: string): TreeLine[] {
  const children = context.childrenByDirectory.get(directory) ?? [];
  return children.flatMap((child, position) => {
    const isLast = position === children.length - 1;
    const name = child.isDirectory ? `${child.name}/` : child.name;
    const ownLine = { namePart: `${prefix}${isLast ? "└── " : "├── "}${name}`, label: child.label };
    if (!child.isDirectory) return [ownLine];
    return [ownLine, ...subtreeLines(context, child.path, `${prefix}${isLast ? "    " : "│   "}`)];
  });
}

function childrenByDirectoryOf(directories: readonly IndexDirectory[]): Map<DirectoryPath, TreeNode[]> {
  const childrenByDirectory = new Map<DirectoryPath, TreeNode[]>(directories.map((directory) => [directory.path, []]));
  for (const directory of directories) {
    const files = directory.files ?? [];
    for (const file of files) {
      const node = { path: file.path, name: nameOf(file.path), isDirectory: false, label: file.summary ?? UNEXPLORED_MARKER };
      childrenByDirectory.get(directory.path)?.push(node);
    }
    if (directory.path === ROOT_DIRECTORY) continue;
    const node = { path: directory.path, name: nameOf(directory.path), isDirectory: true, label: directoryLabel(directory) };
    childrenByDirectory.get(parentDirectoryOf(directory.path))?.push(node);
  }
  for (const children of childrenByDirectory.values()) children.sort((left, right) => compareCodeUnits(sortKey(left), sortKey(right)));
  return childrenByDirectory;
}

function directoryLabel(directory: IndexDirectory): string | null {
  return directory.state === "unexplored" ? UNEXPLORED_MARKER : directory.summary;
}

function sortKey(node: TreeNode): string {
  return node.isDirectory ? `${node.name}/` : node.name;
}

function byPath(left: { path: string }, right: { path: string }): number {
  return compareCodeUnits(left.path, right.path);
}

function compareCodeUnits(left: string, right: string): number {
  if (left === right) return 0;
  return left < right ? -1 : 1;
}

function pathLink(context: MapContext, fromPage: string, path: string): string {
  const text = codeSpan(displayPath(context, path));
  const targetPage = pagePathOf(context, path);
  if (targetPage === null) return text;
  return `[${text}](${relativeLink(fromPage, targetPage)})`;
}

function displayPath(context: MapContext, path: string): string {
  if (path === ROOT_DIRECTORY) return ROOT_DISPLAY_PATH;
  return context.directoryPaths.has(path) ? `${path}/` : path;
}

function pagePathOf(context: MapContext, path: string): string | null {
  if (context.directoryPaths.has(path)) return directoryPagePath(path);
  if (context.filePaths.has(path)) return filePagePath(path);
  return null;
}

function directoryPagePath(directory: DirectoryPath): string {
  return directory === ROOT_DIRECTORY ? MODULE_MAP_PAGE : `${PAGES_DIRECTORY}/${directory}.md`;
}

function filePagePath(file: string): string {
  return `${PAGES_DIRECTORY}/${file}.md`;
}

function relativeLink(fromPage: string, toPage: string): string {
  const relativePath = posix.relative(posix.dirname(fromPage), toPage);
  return relativePath.split("/").map(encodeSegment).join("/");
}

// Parentheses too: they would end a markdown link target
function encodeSegment(segment: string): string {
  return encodeURIComponent(segment).replace(/\(/g, "%28").replace(/\)/g, "%29");
}

function codeSpan(text: string): string {
  const longestBacktickRun = Math.max(0, ...(text.match(/`+/g) ?? []).map((run) => run.length));
  const fence = "`".repeat(longestBacktickRun + 1);
  const padding = text.startsWith("`") || text.endsWith("`") ? " " : "";
  return `${fence}${padding}${text}${padding}${fence}`;
}

function nameOf(path: string): string {
  return path.slice(path.lastIndexOf("/") + 1);
}

function parentDirectoryOf(path: string): DirectoryPath {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY : path.slice(0, lastSlash);
}

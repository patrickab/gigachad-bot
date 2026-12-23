/**
 * Build every rendered page of a repository's map from one RepositorySnapshot; pure, no I/O.
 *
 * - Provides `renderedPagesOf`: page path relative to the output directory (POSIX) -> the page's whole text,
 *   the input of memory-store's `syncPages`, called by `renderMap` (ts/render/render.ts)
 * - Page of a path: the root is `module-map.md`, any other directory `<d>` is `map/<d>.md`, a file `<f>` is `map/<f>.md`
 * - What a directory shows (one line, children, entry points, importsFrom, importedBy) comes from the projections of
 *   ts/views/views.ts only; a file's note is shown through `noteLines` of ts/notes/render.ts
 * - Only `module-map.md` draws a tree (the whole repository); a directory page lists its direct children in one table,
 *   directories first, the one-line column padded to one start in the raw text, and links its parent
 * - A free-prose overview's page shows its whole text once and no separate one line; the tree and Contents keep the one line
 * - A description (an overview's or a note's) is shown only when it adds to the one line: not equal to it after ignoring
 *   case, whitespace and trailing punctuation; where-to-change rows are shown nowhere
 * - Deterministic and location-free: no version, author, time, stale reason, content hash, `!` or `~`, no absolute path;
 *   `?` stands for an unexplored file or a directory without overview; LF line ends, one newline at the end
 * - Links are relative to the linking page's directory, segments percent-encoded, and stand outside the tree's code block;
 *   a path without a page is written without link
 * - The tree is drawn like the `tree` command; siblings sorted by code unit, a directory's name taken with its `/`;
 *   summaries form one column per tree, two spaces after the widest name part (counted in code points), capped at
 *   `TREE_SUMMARY_COLUMN_CAP`; a line without summary has no trailing spaces
 * - A page with interface rows ends with `## Interfaces`: a table, then one entry per row (name, kind and counts, the
 *   defining file of a followed re-export, the signature fenced with `codeFence` of its language (`languageOf`, ts/analysis), the doc comment cut after
 *   `DOCUMENTATION_LINE_CAP` lines); the rows and their order come from `interfacesOfFile` resp. the directory's full view, never filtered or sorted here
 * - A name in the table links to its entry: by anchor `interface-<name>` on the file page that defines it, a followed
 *   re-export to the defining file's entry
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
const SUMMARY_SEPARATOR = " — ";
/** The summary column of a tree never starts further right; a longer name part keeps `TREE_SUMMARY_GAP` to its summary. */
const TREE_SUMMARY_COLUMN_CAP = 50;
const TREE_SUMMARY_GAP = "  ";
const CODE_FENCE = "```";
/** A longer doc comment is cut on a page, so one interface never buries the rest. */
const DOCUMENTATION_LINE_CAP = 40;
const INTERFACE_TABLE_HEADER = [
  "| Name | Kind | Imported by (files) | Uses | Description | Location |",
  "| --- | --- | --- | --- | --- | --- |",
];
const INTERFACE_ANCHOR_PREFIX = "interface-";
const CONTENTS_TABLE_HEADER = { name: "Name", line: "Description" };
const TRAILING_PUNCTUATION = /\p{P}+$/u;
const WHITESPACE = /\s+/g;

/** One drawn line of a tree: the branch characters with the name, and the summary, null for none. */
interface TreeLine {
  namePart: string;
  label: string | null;
}

/** One entry of the drawn tree: a directory or a file with the text after its name, null for none. */
interface TreeNode {
  path: string;
  name: string;
  isDirectory: boolean;
  label: string | null;
}

/** One row of a directory page's Contents table: the sort key, the linked name cell and the one-line cell. */
interface ContentsRow {
  sortName: string;
  name: string;
  line: string;
}

/** A directory's view at full detail. */
type FullDirectoryView = DirectoryMapView & { full: DirectoryFull };

/** What every page builder reads: the snapshot, the index's files and the paths that have a page. */
interface MapContext {
  snapshot: RepositorySnapshot;
  childrenByDirectory: ReadonlyMap<DirectoryPath, TreeNode[]>;
  /** Every file of the map as the index shows it, sorted by path. */
  indexFiles: IndexFile[];
  directoryPaths: ReadonlySet<DirectoryPath>;
  filePaths: ReadonlySet<string>;
  /** `path\nname` of every interface row: the entries a file page holds. */
  interfaceKeys: ReadonlySet<string>;
}

/** Every page of the map: `module-map.md`, one per other directory and one per file, keyed by path relative to the output directory. */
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

/**
 * `?` without overview; else the overview's text once, then its boundaries and where-to-change rows.
 *
 * - Structured: the one line, then the description when it adds to the line
 * - Free prose (no `parts.summary`): the whole text only, since the view's one line is its first paragraph
 */
function overviewBlocks(view: FullDirectoryView): string[][] {
  const { overview } = view.full;
  if (overview === null) return [[UNEXPLORED_MARKER]];
  const { summary, description, boundaries, whereToChange } = overview.parts;
  const isFreeProse = summary === null;
  const oneLineBlock = isFreeProse || view.summary === null ? [] : [[view.summary]];
  const isDescriptionShown = isFreeProse ? description.trim() !== "" : descriptionAdds(description, view.summary);
  const descriptionBlock = isDescriptionShown ? [[description]] : [];
  const boundariesBlock = boundaries.length === 0 ? [] : [["## Boundaries", "", ...boundaries.map((line) => `- ${line}`)]];
  const whereToChangeBlock = whereToChange.length === 0 ? [] : [["## Where to change", "", ...whereToChange.map((row) => `- ${changeRowLine(row)}`)]];
  return [...oneLineBlock, ...descriptionBlock, ...boundariesBlock, ...whereToChangeBlock];
}

/** Whether `description` says more than `oneLine`: not empty and not equal to it after ignoring case, whitespace and trailing punctuation. */
function descriptionAdds(description: string, oneLine: string | null): boolean {
  if (description.trim() === "") return false;
  return oneLine === null || comparableText(description) !== comparableText(oneLine);
}

function comparableText(text: string): string {
  return text.replace(WHITESPACE, "").replace(TRAILING_PUNCTUATION, "").toLowerCase();
}

/**
 * The direct children as one table: subdirectories, then files, each linked by name with its one line, `?` for none.
 *
 * - The cells are padded so the one-line column starts at the same character of every raw row
 */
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

/** One child's cells: its name linked to its page, its one line as table text. */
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

/** One line per file of `files` that has an entry line: the link to its page, then the entry line. */
function entryPointLines(context: MapContext, page: string, files: readonly IndexFile[]): string[] {
  return files.flatMap((file) => (file.entry === undefined ? [] : [`${pathLink(context, page, file.path)}${SUMMARY_SEPARATOR}${file.entry}`]));
}

/** A heading with one bullet per line; no block when there are no lines. */
function linkSection(heading: string, lines: readonly string[]): string[] {
  if (lines.length === 0) return [];
  return [`## ${heading}`, "", ...lines.map((line) => `- ${line}`)];
}

/**
 * The interface table in the rows' order, then one entry per row: name line, signature block, doc comment; no section without rows.
 *
 * - A file page anchors each entry as `interface-<name>`: names are unique within one file
 */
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

/**
 * The link to the entry `row` stands for: the defining file's entry for a followed re-export, else the row's own.
 *
 * - On the page holding the entry the link is the bare anchor; a namespace or a definition without entry links its page
 */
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

/** The defining file of a followed re-export, linked to its entry like the row's name. */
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

/** An anchor on a file page, a bold name line with location, kind and counts, the defining file of a followed re-export, the fenced signature, the capped doc comment. */
function interfaceEntry(context: MapContext, page: string, row: FileInterface, isFilePage: boolean): string[] {
  const anchorLines = isFilePage ? [`<a id="${interfaceAnchor(row.name)}"></a>`, ""] : [];
  const counts = `×${row.importedBy.length} files · ×${row.useCount} uses`;
  const nameLine = `**${codeSpan(row.name)}** · ${codeSpan(interfaceLocation(row))} · ${row.kind} · ${counts}`;
  const definedInLines = row.definedIn === undefined ? [] : ["", `Defined in ${definedInLink(context, page, row, row.definedIn)}`];
  const signatureLines = row.signature === "" ? [] : ["", `${CODE_FENCE}${languageTagOf(row.path)}`, row.signature, CODE_FENCE];
  const documentationLines = row.documentation === "" ? [] : ["", ...cappedDocumentation(row.documentation)];
  return [...anchorLines, nameLine, ...definedInLines, ...signatureLines, ...documentationLines];
}

/** The doc comment's lines, cut after `DOCUMENTATION_LINE_CAP` with a line saying how many follow. */
function cappedDocumentation(documentation: string): string[] {
  const lines = documentation.split("\n");
  if (lines.length <= DOCUMENTATION_LINE_CAP) return lines;
  const omittedLineCount = lines.length - DOCUMENTATION_LINE_CAP;
  return [...lines.slice(0, DOCUMENTATION_LINE_CAP), "", `… ${omittedLineCount} more lines in the source`];
}

/** The code-fence tag of `path`'s language; a signature comes from an analysed file, so its language has a grammar. */
function languageTagOf(path: string): string {
  const support = languageOf(path);
  if (!support.grammar) throw new Error(`No language tag for the signatures of "${path}": only files of a language with a grammar offer interfaces`);
  return support.codeFence;
}

/** A code span inside a table cell: a `|` escaped so the row keeps its columns (a code span shows `<` as text already). */
function tableCodeSpan(text: string): string {
  return codeSpan(text.replace(/\|/g, "\\|"));
}

/** Plain text inside a table cell: `|` and `<` shown as text, the row keeps its columns. */
function tableText(text: string): string {
  return text.replace(/\|/g, "\\|").replace(/</g, "&lt;");
}

/** Blocks separated by one blank line, empty blocks dropped, one newline at the end. */
function pageText(blocks: readonly string[][]): string {
  const presentBlocks = blocks.filter((block) => block.length > 0);
  return `${presentBlocks.map((block) => block.join("\n")).join("\n\n")}\n`;
}

/** The whole repository's tree in a fenced code block, its first line `.`. */
function treeBlock(context: MapContext): string[] {
  return ["", "```text", ".", ...alignedTreeLines(subtreeLines(context, ROOT_DIRECTORY, "")), "```"];
}

/** Each line's summary at one column: two spaces after the widest name part, at most `TREE_SUMMARY_COLUMN_CAP`. */
function alignedTreeLines(lines: readonly TreeLine[]): string[] {
  const widestNamePart = Math.max(0, ...lines.map((line) => displayWidth(line.namePart)));
  const summaryColumn = Math.min(widestNamePart + TREE_SUMMARY_GAP.length, TREE_SUMMARY_COLUMN_CAP);
  return lines.map(({ namePart, label }) => {
    if (label === null) return namePart;
    const gapWidth = Math.max(summaryColumn - displayWidth(namePart), TREE_SUMMARY_GAP.length);
    return `${namePart}${" ".repeat(gapWidth)}${label}`;
  });
}

/** Characters as displayed in a monospace block: code points, so a box-drawing character counts one. */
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

/** Each directory's subdirectories and own files as tree nodes, siblings sorted by name, a directory's with its `/`. */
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

/** `?` when unexplored, else the directory's one line (a free-prose overview's first paragraph); null without overview text. */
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

/** `path` as a code span linked to its page, or without link when it has none. */
function pathLink(context: MapContext, fromPage: string, path: string): string {
  const text = codeSpan(displayPath(context, path));
  const targetPage = pagePathOf(context, path);
  if (targetPage === null) return text;
  return `[${text}](${relativeLink(fromPage, targetPage)})`;
}

/** The root as `.`, a directory with its trailing `/`, a file as is. */
function displayPath(context: MapContext, path: string): string {
  if (path === ROOT_DIRECTORY) return ".";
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

/** The link from `fromPage` to `toPage`, both relative to the output directory: relative, POSIX, each segment percent-encoded. */
function relativeLink(fromPage: string, toPage: string): string {
  const relativePath = posix.relative(posix.dirname(fromPage), toPage);
  return relativePath.split("/").map(encodeSegment).join("/");
}

/** Percent-encode a path segment, parentheses included: they would end a markdown link target. */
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

/** The directory directly holding `path`; "" for a path at the root. */
function parentDirectoryOf(path: string): DirectoryPath {
  const lastSlash = path.lastIndexOf("/");
  return lastSlash === -1 ? ROOT_DIRECTORY : path.slice(0, lastSlash);
}

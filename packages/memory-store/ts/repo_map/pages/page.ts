/**
 * The overview of a directory: which version a tree shows and why it is stale, and writing or confirming a version
 * against the tree of a commit.
 */
import { headCommit } from "../git.ts";
import { MAX_LINE_CHARS, readHeadersAt } from "../module-map/module-lines.ts";
import { readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import {
  RepoMapError,
  type Author,
  type ChangeRow,
  type DirectoryPath,
  type Overview,
  type OverviewConfirm,
  type OverviewContent,
  type OverviewParts,
  type OverviewPartsWrite,
  type OverviewWrite,
  type PageFile,
  type WriteResult,
} from "../types.ts";
import {
  appendConfirm,
  appendOverview,
  overviewVersions,
  versionForBaseline,
  type AppendResult,
  type Baseline,
  type StoredOverview,
  type VersionAppend,
} from "./overviews.ts";
import { pageBaseline, staleReasons } from "./staleness.ts";

const MAX_TEXT_CHARACTERS = 4_000;
const ROOT_DIRECTORY = "";

/** The own files of a directory with their headers, and its child directories. */
export interface DirectoryContents {
  readonly files: readonly PageFile[];
  readonly childPaths: readonly DirectoryPath[];
}

interface DirectoryAt extends DirectoryContents {
  directory: DirectoryPath;
  commit: string;
  tree: ModuleTree;
  /** Of every file in or below the directory that has one. */
  headers: ReadonlyMap<string, string>;
}

/** The directory a tree path sits in; a folder path ends in '/'. */
function parentOf(path: string): DirectoryPath {
  const segments = path.replace(/\/$/, "").split("/");
  return segments.slice(0, -1).join("/");
}

/** The own files and child directories of a directory, each in tree order. */
interface OwnPaths {
  readonly filePaths: readonly string[];
  readonly childPaths: readonly DirectoryPath[];
}

const NO_OWN_PATHS: OwnPaths = { filePaths: [], childPaths: [] };

// Grouped once per tree, else a read of all directories would go through all paths for each of them
const ownPathsByTree = new WeakMap<ModuleTree, ReadonlyMap<DirectoryPath, OwnPaths>>();

function groupByParent(tree: ModuleTree): ReadonlyMap<DirectoryPath, OwnPaths> {
  const groups = new Map<DirectoryPath, { filePaths: string[]; childPaths: DirectoryPath[] }>();
  for (const path of tree.paths) {
    const parent = parentOf(path);
    let group = groups.get(parent);
    if (group === undefined) {
      group = { filePaths: [], childPaths: [] };
      groups.set(parent, group);
    }
    if (path.endsWith("/")) group.childPaths.push(path.slice(0, -1));
    else group.filePaths.push(path);
  }
  return groups;
}

function ownPathsOf(tree: ModuleTree, directory: DirectoryPath): OwnPaths {
  let groups = ownPathsByTree.get(tree);
  if (groups === undefined) {
    groups = groupByParent(tree);
    ownPathsByTree.set(tree, groups);
  }
  return groups.get(directory) ?? NO_OWN_PATHS;
}

const isBelow = (directory: DirectoryPath, path: string): boolean =>
  directory === ROOT_DIRECTORY || path.startsWith(`${directory}/`);

/** `directory` and every directory of `tree` below it, sorted. */
export function directoriesFrom(tree: ModuleTree, directory: DirectoryPath): DirectoryPath[] {
  const folders = tree.paths.filter((path) => path.endsWith("/")).map((path) => path.slice(0, -1));
  return [directory, ...folders.filter((path) => isBelow(directory, path))].sort();
}

/** The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). */
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents {
  const { filePaths, childPaths } = ownPathsOf(tree, directory);
  const files = filePaths.map((path) => ({ path, header: headers.get(path) ?? null }));
  return { files, childPaths };
}

/** The directory an overview is written for, at the commit it names, else HEAD; throws `no_such_directory`. */
async function readDirectoryAt({ repositoryDir, directory, commit: namedCommit }: OverviewConfirm): Promise<DirectoryAt> {
  const commit = namedCommit ?? (await headCommit(repositoryDir));
  const tree = await readTreeAt(repositoryDir, commit);
  const isDirectoryOfTree = directory === ROOT_DIRECTORY || tree.paths.includes(`${directory}/`);
  if (!isDirectoryOfTree) {
    throw new RepoMapError("no_such_directory", `"${directory}" is no directory of the module tree at ${commit}`);
  }
  const filePaths = tree.paths.filter((path) => !path.endsWith("/") && isBelow(directory, path));
  const headers = await readHeadersAt(repositoryDir, commit, filePaths);
  return { directory, commit, tree, headers, ...directoryContentsOf(tree, directory, headers) };
}

function baselineOf(contents: DirectoryContents, overviews: Map<DirectoryPath, StoredOverview>): Baseline {
  // The text stored at the write, not its rendering today: a changed rendering must mark no parent stale
  const childOverviewTexts = new Map(contents.childPaths.map((path) => [path, overviews.get(path)?.text ?? null]));
  return pageBaseline(contents.files, childOverviewTexts);
}

/**
 * The overview each directory of `versionsByDirectory` shows in `tree`; a directory missing there counts as having none,
 * which can change the version its parent shows.
 */
export function overviewsForTree(
  tree: ModuleTree,
  headers: ReadonlyMap<string, string | null>,
  versionsByDirectory: ReadonlyMap<DirectoryPath, readonly StoredOverview[]>,
): Map<DirectoryPath, StoredOverview> {
  const overviews = new Map<DirectoryPath, StoredOverview>();
  // A path sorts before every path below it, so the reverse order chooses children before their parent.
  const childrenFirst = [...versionsByDirectory].sort(([first], [second]) => (first < second ? 1 : -1));
  for (const [directory, versions] of childrenFirst) {
    const baseline = baselineOf(directoryContentsOf(tree, directory, headers), overviews);
    const overview = versionForBaseline(versions, baseline);
    if (overview !== undefined) overviews.set(directory, overview);
  }
  return overviews;
}

/** The overviews shown for a directory and everything below it, at its commit. */
async function overviewsAt({ directory, tree, headers }: DirectoryAt, store: ResolvedStore): Promise<Map<DirectoryPath, StoredOverview>> {
  const versionsByDirectory = await overviewVersions(store, directoriesFrom(tree, directory));
  return overviewsForTree(tree, headers, versionsByDirectory);
}

function partsOf(stored: StoredOverview): OverviewParts {
  return stored.parts ?? { summary: null, description: stored.text, boundaries: [], whereToChange: [] };
}

function overviewOf(stored: StoredOverview, pageBaselineNow: Baseline): Overview {
  return {
    text: stored.parts == null ? stored.text : renderPartsText(stored.parts),
    parts: partsOf(stored),
    version: stored.version,
    author: stored.author,
    time: stored.time,
    stale: staleReasons(stored.baseline, pageBaselineNow),
  };
}

/** The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none. */
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null {
  const stored = overviews.get(directory);
  return stored === undefined ? null : overviewOf(stored, baselineOf(contents, overviews));
}

/** Whether `value` holds text and, once trimmed, no line break. */
export function isOneLine(value: string): boolean {
  const trimmed = value.trim();
  return trimmed !== "" && !/[\r\n]/.test(trimmed);
}

/** Throws `invalid_author` unless role and id are each one non-empty line. */
export function checkAuthor(author: Author): void {
  if (isOneLine(author.role) && isOneLine(author.id)) return;
  throw new RepoMapError("invalid_author", `author role and id must each be one non-empty line, got ${JSON.stringify(author)}`);
}

function checkedText(text: string): string {
  const trimmed = text.trim();
  if (trimmed === "") throw new RepoMapError("invalid_text", "overview text is empty");
  if (trimmed.length > MAX_TEXT_CHARACTERS) {
    throw new RepoMapError("invalid_text", `overview text has ${trimmed.length} characters, the limit is ${MAX_TEXT_CHARACTERS}`);
  }
  return trimmed;
}

function invalidOverview(field: string, reason: string): RepoMapError {
  return new RepoMapError("invalid_overview", `overview ${field} ${reason}`);
}

function checkedLine(field: string, value: string, maxChars = Number.POSITIVE_INFINITY): string {
  if (!isOneLine(value)) throw invalidOverview(field, `must be one non-empty line, got ${JSON.stringify(value)}`);
  const trimmed = value.trim();
  if (trimmed.length > maxChars) throw invalidOverview(field, `has ${trimmed.length} characters, the limit is ${maxChars}`);
  return trimmed;
}

function checkedDescription(description = ""): string {
  const trimmed = description.trim();
  if (trimmed.length > MAX_TEXT_CHARACTERS) {
    throw invalidOverview("description", `has ${trimmed.length} characters, the limit is ${MAX_TEXT_CHARACTERS}`);
  }
  return trimmed;
}

function checkedRow(row: ChangeRow, index: number): ChangeRow {
  const field = `whereToChange[${index}]`;
  const change = checkedLine(`${field}.change`, row.change);
  if (row.paths.length === 0) throw invalidOverview(`${field}.paths`, "is empty");
  const paths = [...new Set(row.paths.map((path) => path.trim()))].sort();
  return { change, paths };
}

/** The parts trimmed and normalised; the rows' paths are not checked against the tree yet. */
function checkedParts(parts: OverviewPartsWrite): OverviewParts {
  return {
    summary: checkedLine("summary", parts.summary, MAX_LINE_CHARS),
    description: checkedDescription(parts.description),
    boundaries: (parts.boundaries ?? []).map((boundary, index) => checkedLine(`boundaries[${index}]`, boundary)),
    whereToChange: (parts.whereToChange ?? []).map(checkedRow),
  };
}

/** Whether `path` is a file or directory of `tree` strictly below `directory`, written without a trailing "/". */
function isMapPathBelow(tree: ModuleTree, directory: DirectoryPath, path: string): boolean {
  const isMapPath = !path.endsWith("/") && (tree.paths.includes(path) || tree.paths.includes(`${path}/`));
  return isMapPath && isBelow(directory, path);
}

function checkRowPaths(parts: OverviewParts, directoryAt: DirectoryAt): void {
  parts.whereToChange.forEach((row, index) => {
    const outsidePath = row.paths.find((path) => !isMapPathBelow(directoryAt.tree, directoryAt.directory, path));
    if (outsidePath === undefined) return;
    throw invalidOverview(
      `whereToChange[${index}].paths`,
      `names "${outsidePath}", no file or directory of the map inside "${directoryAt.directory}" at ${directoryAt.commit}; ` +
        `expected a repository-relative path below it without "./" or trailing "/"`,
    );
  });
}

function shownSections(parts: OverviewParts): string[] {
  const sections = [parts.summary ?? ""];
  if (parts.description !== "") sections.push(parts.description);
  if (parts.boundaries.length > 0) {
    sections.push(["Boundaries:", ...parts.boundaries.map((boundary) => `- ${boundary}`)].join("\n"));
  }
  if (parts.whereToChange.length > 0) sections.push(["Where to change:", ...parts.whereToChange.map((row) => `- ${changeRowLine(row)}`)].join("\n"));
  return sections;
}

/** One where-to-change row as readers see it: the change, then its paths. */
export function changeRowLine({ change, paths }: ChangeRow): string {
  return `${change}: ${paths.map((path) => `\`${path}\``).join(", ")}`;
}

/** The text of a structured overview; its first line is the summary. */
function renderPartsText(parts: OverviewParts): string {
  return shownSections(parts).join("\n\n");
}

/** The text of a new version with the parts it renders, none for free prose. */
function checkedContent({ text, parts }: OverviewContent): { text: string; parts?: OverviewParts } {
  // Input from outside the type system can hold both or neither
  if (text !== undefined && parts !== undefined) throw invalidOverview("write", "gives both text and parts");
  if (parts !== undefined) {
    const storedParts = checkedParts(parts);
    return { text: renderPartsText(storedParts), parts: storedParts };
  }
  if (text === undefined) throw invalidOverview("write", "gives neither text nor parts");
  return { text: checkedText(text) };
}

/** Store a new overview of a directory in place of the version `base`; a refusal stores nothing. */
export async function writeOverview(write: OverviewWrite): Promise<WriteResult> {
  checkAuthor(write.author);
  const content = checkedContent(write);
  const directoryAt = await readDirectoryAt(write);
  if (content.parts !== undefined) checkRowPaths(content.parts, directoryAt);
  return storeVersion(write, directoryAt, (store, version) => appendOverview(store, { ...version, ...content }));
}

/** Store that the version `base` still holds: a new version with its text and parts, no longer stale. */
export async function confirmOverview(confirm: OverviewConfirm): Promise<WriteResult> {
  checkAuthor(confirm.author);
  return storeVersion(confirm, await readDirectoryAt(confirm), appendConfirm);
}

async function storeVersion(
  request: OverviewConfirm,
  directoryAt: DirectoryAt,
  append: (store: ResolvedStore, version: VersionAppend) => Promise<AppendResult>,
): Promise<WriteResult> {
  const { directory, base, author } = request;
  const store = await resolveStore(request.repositoryDir, { store: request.store, root: request.root });
  const baseline = baselineOf(directoryAt, await overviewsAt(directoryAt, store));
  const result = await append(store, { directory, base, author, baseline });
  if (!result.ok) return { ok: false, reason: "stale_base", current: overviewOf(result.current, baseline) };
  return { ok: true, overview: overviewOf(result.stored, baseline) };
}

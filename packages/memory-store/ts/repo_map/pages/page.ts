/**
 * The page of a directory at a commit and the writing of its overview: `readPage` and `writeOverview`.
 *
 * - Consumes the commit readers of ts/module-map (`readTreeAt`, `readHeadersAt`), `headCommit` of ts/git.ts,
 *   the stored versions of ts/pages/overviews.ts, the staleness rule of ts/pages/staleness.ts, `resolveStore` of
 *   ts/store.ts and the read of some paths of ts/notes/read.ts (a page's files with their notes and states)
 * - Provides the operations `readPage` and `writeOverview` of the contract repo-map-pages, `checkAuthor` to the note writers,
 *   and `directoriesFrom`, `directoryContentsOf`, `overviewsForTree` and `overviewWithReasons` to ts/notes/snapshot.ts,
 *   so a snapshot shows the versions and stale reasons the pages show
 * - Reads the tree of a commit, never the working tree; a read creates nothing in the store but the checkout record of `resolveStore` and its directory
 * - Both operations resolve their store through `resolveStore` (the store under the memory-store root,
 *   whatever the checkout holds)
 * - Which version a directory shows depends on the texts chosen for its children, theirs on their children's and so on:
 *   both operations read the headers and overview logs of the directory and everything below it, never those beside it
 * - An overview is free prose (`text`) or structured (`parts`, validated and refused with `invalid_overview` before any
 *   append); a structured version stores the rendering of its parts with the where-to-change rows as text, whose first
 *   line is the summary; the parents' baselines compare that stored text, so unchanged parts render the same text and
 *   no stored version turns stale
 * - A structured overview reads with `text` rendered from its parts at the read, the where-to-change rows included,
 *   also for versions stored before
 * - A structured description may be empty (stored as ""); no rendering prints an empty paragraph for it
 * - A page file carries `note` and `noteStatus` only when it has a note, so a file without stays `{ path, header }`;
 *   overview staleness never looks at notes
 * - A tree's paths are grouped by parent once per tree object (cached weakly), so reading every page stays linear;
 *   this assumes a `ModuleTree` is never mutated after it is read
 */
import { headCommit } from "../git.ts";
import { MAX_LINE_CHARS, readHeadersAt } from "../module-map/module-lines.ts";
import { readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { readEntries } from "../notes/read.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import {
  RepoMapError,
  type Author,
  type ChangeRow,
  type DirectoryPath,
  type Overview,
  type OverviewParts,
  type OverviewPartsWrite,
  type OverviewWrite,
  type Page,
  type PageFile,
  type StoreOptions,
  type WriteResult,
} from "../types.ts";
import { appendOverview, overviewVersions, versionForBaseline, type Baseline, type StoredOverview } from "./overviews.ts";
import { pageBaseline, staleReasons } from "./staleness.ts";

const MAX_TEXT_CHARACTERS = 4_000;
const ROOT_DIRECTORY = "";

/** The own files of a directory with their headers, and its child directories. */
export interface DirectoryContents {
  files: PageFile[];
  childPaths: DirectoryPath[];
}

/** A directory of the tree of a commit: its own files with headers and its child directories. */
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

interface OwnPaths {
  filePaths: string[];
  childPaths: DirectoryPath[];
}

const NO_OWN_PATHS: OwnPaths = { filePaths: [], childPaths: [] };

/** Each tree's paths grouped by parent, built once per tree so a read of all pages stays linear in the paths. */
const ownPathsByTree = new WeakMap<ModuleTree, Map<DirectoryPath, OwnPaths>>();

/** The paths of `tree` grouped by their parent directory, each group in tree order. */
function groupByParent(tree: ModuleTree): Map<DirectoryPath, OwnPaths> {
  const groups = new Map<DirectoryPath, OwnPaths>();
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

/** The own file paths and child directories of `directory` in `tree`; callers must not mutate them. */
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
  return { files, childPaths: [...childPaths] };
}

async function readDirectoryAt(repositoryDir: string, directory: DirectoryPath, commit: string): Promise<DirectoryAt> {
  const tree = await readTreeAt(repositoryDir, commit);
  const isDirectoryOfTree = directory === ROOT_DIRECTORY || tree.paths.includes(`${directory}/`);
  if (!isDirectoryOfTree) {
    throw new RepoMapError("no_such_directory", `"${directory}" is no directory of the module tree at ${commit}`);
  }
  const filePaths = tree.paths.filter((path) => !path.endsWith("/") && isBelow(directory, path));
  const headers = await readHeadersAt(repositoryDir, commit, filePaths);
  return { directory, commit, tree, headers, ...directoryContentsOf(tree, directory, headers) };
}

/** The baseline of `contents` with the overviews chosen for its children. */
function baselineOf(contents: DirectoryContents, overviews: Map<DirectoryPath, StoredOverview>): Baseline {
  const childOverviewTexts = new Map(contents.childPaths.map((path) => [path, overviews.get(path)?.text ?? null]));
  return pageBaseline(contents.files, childOverviewTexts);
}

/**
 * The overview each directory of `versionsByDirectory` shows in `tree`.
 *
 * `versionsByDirectory` must cover every directory below each of its directories: a parent's choice follows its children's.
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

/** The stored parts; a free-prose version reads with its text as description and no summary. */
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

function firstLine(text: string): string {
  return text.split("\n")[0] as string;
}

/** The own files of `directoryAt`, each noted one with the note that matches its content, else its newest, and that note's state at the directory's commit. */
async function filesWithNotes(repositoryDir: string, directoryAt: DirectoryAt, store: StoreOptions): Promise<PageFile[]> {
  const filePaths = directoryAt.files.map((file) => file.path);
  const entries = await readEntries(repositoryDir, filePaths, {
    store: store.store,
    root: store.root,
    commit: directoryAt.commit,
    tree: directoryAt.tree,
  });
  const entriesByPath = new Map(entries.map((entry) => [entry.path, entry] as const));
  return directoryAt.files.map((file) => {
    const entry = entriesByPath.get(file.path);
    if (entry?.note == null) return file;
    return { ...file, note: entry.note, noteStatus: entry.status };
  });
}

/** The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. */
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page> {
  const commit = options.commit ?? (await headCommit(repositoryDir));
  const store = await resolveStore(repositoryDir, options);
  const directoryAt = await readDirectoryAt(repositoryDir, directory, commit);
  const overviews = await overviewsAt(directoryAt, store);
  const files = await filesWithNotes(repositoryDir, directoryAt, store);
  const children = directoryAt.childPaths.map((path) => {
    const childText = overviews.get(path)?.text;
    return { path, overviewLine: childText === undefined ? null : firstLine(childText) };
  });
  return {
    directory,
    commit,
    overview: overviewWithReasons(directory, directoryAt, overviews),
    files,
    children,
  };
}

function isOneLine(value: string): boolean {
  const trimmed = value.trim();
  return trimmed !== "" && !/[\r\n]/.test(trimmed);
}

/** Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. */
export function checkAuthor(author: Author): void {
  if (isOneLine(author.role) && isOneLine(author.id)) return;
  throw new RepoMapError("invalid_author", `author role and id must each be one non-empty line, got ${JSON.stringify(author)}`);
}

/** The trimmed text; throws when it is empty or over the limit. */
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

/** The trimmed `value`; throws `invalid_overview` naming `field` unless it is one non-empty line of at most `maxChars`. */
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

/** The trimmed, normalised parts; throws `invalid_overview` on every field check that needs no tree. */
function checkedParts(parts: OverviewPartsWrite): OverviewParts {
  return {
    summary: checkedLine("summary", parts.summary, MAX_LINE_CHARS),
    description: checkedDescription(parts.description),
    boundaries: (parts.boundaries ?? []).map((boundary, index) => checkedLine(`boundaries[${index}]`, boundary)),
    whereToChange: (parts.whereToChange ?? []).map(checkedRow),
  };
}

/** True when `path` is a file or a non-root directory of `tree` strictly below `directory`, in the map's form. */
function isMapPathBelow(tree: ModuleTree, directory: DirectoryPath, path: string): boolean {
  const isMapPath = !path.endsWith("/") && (tree.paths.includes(path) || tree.paths.includes(`${path}/`));
  return isMapPath && isBelow(directory, path);
}

/** Throws `invalid_overview` for the first row path that is no file or directory of the map inside the directory. */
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

/** The markdown sections readers see: summary, description when not empty, boundaries, where-to-change rows. */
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

/** The stored and shown text of a structured overview; its first line is the summary. */
function renderPartsText(parts: OverviewParts): string {
  return shownSections(parts).join("\n\n");
}

/** The new version's text and parts, checked before any tree is read; both undefined = confirm. */
function checkedContent(write: OverviewWrite): { text?: string; parts?: OverviewParts } {
  if (write.text !== undefined && write.parts !== undefined) throw invalidOverview("write", "gives both text and parts");
  if (write.parts !== undefined) {
    const parts = checkedParts(write.parts);
    return { text: renderPartsText(parts), parts };
  }
  return { text: write.text === undefined ? undefined : checkedText(write.text) };
}

/**
 * Store a new version of the overview of `write.directory` when `write.base` is the one its page shows at `commit`.
 *
 * - `text` writes free prose, `parts` a structured overview, neither confirms the shown version
 * - Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing
 */
export async function writeOverview(write: OverviewWrite): Promise<WriteResult> {
  checkAuthor(write.author);
  const { text, parts } = checkedContent(write);
  const commit = write.commit ?? (await headCommit(write.repositoryDir));
  const directoryAt = await readDirectoryAt(write.repositoryDir, write.directory, commit);
  if (parts !== undefined) checkRowPaths(parts, directoryAt);
  const store = await resolveStore(write.repositoryDir, { store: write.store, root: write.root });
  const baseline = baselineOf(directoryAt, await overviewsAt(directoryAt, store));

  const result = await appendOverview(store, {
    directory: write.directory,
    base: write.base,
    author: write.author,
    text,
    parts,
    baseline,
  });
  if (!result.ok) return { ok: false, reason: "stale_base", current: overviewOf(result.current, baseline) };
  return { ok: true, overview: overviewOf(result.stored, baseline) };
}

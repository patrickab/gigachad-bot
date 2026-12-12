/**
 * The page of a directory at a commit and the writing of its overview: `readPage` and `writeOverview`.
 *
 * - Consumes the commit readers of ts/module-map (`readTreeAt`, `readHeadersAt`), `headCommit` of ts/git.ts,
 *   the stored versions of ts/pages/overviews.ts, the staleness rule of ts/pages/staleness.ts, `resolveStore` of
 *   ts/store.ts and the read of some paths of ts/notes/read.ts (a page's files with their notes and states)
 * - Provides the operations `readPage` and `writeOverview` of the contract repo-map-pages, `checkAuthor` to the note writers,
 *   and `directoryContentsOf` and `overviewWithReasons` to ts/notes/snapshot.ts, so a snapshot's stale reasons are the page's
 * - Reads the tree of a commit, never the working tree; a read creates nothing in the store but the checkout record of `resolveStore` and its directory
 * - Both operations resolve their store through `resolveStore` (the store under the memory-store root,
 *   whatever the checkout holds); they open the overview logs of the page's directory and its children only
 * - A page file carries `note` and `noteStatus` only when it has a note, so a file without stays `{ path, header }`;
 *   overview staleness never looks at notes
 */
import { headCommit } from "../git.ts";
import { readHeadersAt } from "../module-map/module-lines.ts";
import { readTreeAt, type ModuleTree } from "../module-map/tree.ts";
import { readEntries } from "../notes/read.ts";
import { resolveStore } from "../store.ts";
import {
  RepoMapError,
  type Author,
  type DirectoryPath,
  type Overview,
  type OverviewWrite,
  type Page,
  type PageFile,
  type StoreOptions,
  type WriteResult,
} from "../types.ts";
import { appendOverview, latestOverviews, type Baseline, type StoredOverview } from "./overviews.ts";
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
}

/** The directory a tree path sits in; a folder path ends in '/'. */
function parentOf(path: string): DirectoryPath {
  const segments = path.replace(/\/$/, "").split("/");
  return segments.slice(0, -1).join("/");
}

/** The own file paths and child directories of `directory` in `tree`. */
function ownPathsOf(tree: ModuleTree, directory: DirectoryPath): { filePaths: string[]; childPaths: DirectoryPath[] } {
  const ownPaths = tree.paths.filter((path) => parentOf(path) === directory);
  const filePaths = ownPaths.filter((path) => !path.endsWith("/"));
  const childPaths = ownPaths.filter((path) => path.endsWith("/")).map((path) => path.slice(0, -1));
  return { filePaths, childPaths };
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

async function readDirectoryAt(repositoryDir: string, directory: DirectoryPath, commit: string): Promise<DirectoryAt> {
  const tree = await readTreeAt(repositoryDir, commit);
  const isDirectoryOfTree = directory === ROOT_DIRECTORY || tree.paths.includes(`${directory}/`);
  if (!isDirectoryOfTree) {
    throw new RepoMapError("no_such_directory", `"${directory}" is no directory of the module tree at ${commit}`);
  }
  const headers = await readHeadersAt(repositoryDir, commit, ownPathsOf(tree, directory).filePaths);
  return { directory, commit, tree, ...directoryContentsOf(tree, directory, headers) };
}

/** The baseline of `contents` with the latest overviews of its children. */
function baselineOf(contents: DirectoryContents, overviews: Map<DirectoryPath, StoredOverview>): Baseline {
  const childOverviewTexts = new Map(contents.childPaths.map((path) => [path, overviews.get(path)?.text ?? null]));
  return pageBaseline(contents.files, childOverviewTexts);
}

function overviewOf(stored: StoredOverview, pageBaselineNow: Baseline): Overview {
  return {
    text: stored.text,
    version: stored.version,
    author: stored.author,
    time: stored.time,
    stale: staleReasons(stored.baseline, pageBaselineNow),
  };
}

/** The latest overview of `directory` with its stale reasons for `contents`; null when it has none. */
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

/** The own files of `directoryAt`, each noted one with its latest note and that note's state at the directory's commit. */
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
  const overviews = await latestOverviews(store, [directory, ...directoryAt.childPaths]);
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

/** Store a new version of the overview of `write.directory` when `write.base` is its latest; omitted text confirms. */
export async function writeOverview(write: OverviewWrite): Promise<WriteResult> {
  checkAuthor(write.author);
  const text = write.text === undefined ? undefined : checkedText(write.text);
  const commit = write.commit ?? (await headCommit(write.repositoryDir));
  const directoryAt = await readDirectoryAt(write.repositoryDir, write.directory, commit);
  const store = await resolveStore(write.repositoryDir, { store: write.store, root: write.root });
  const baseline = baselineOf(directoryAt, await latestOverviews(store, directoryAt.childPaths));

  const result = await appendOverview(store, {
    directory: write.directory,
    base: write.base,
    author: write.author,
    text,
    baseline,
  });
  if (!result.ok) return { ok: false, reason: "stale_base", current: overviewOf(result.current, baseline) };
  return { ok: true, overview: overviewOf(result.stored, baseline) };
}

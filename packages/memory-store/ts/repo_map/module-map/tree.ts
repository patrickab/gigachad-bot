/**
 * Decides which files belong to a repository's map: the tracked ones without submodules, tests, `.docs/` and what the
 * default ignore list and the repository's own `.repomapignore` exclude. The own list can bring a file back with `!pattern`.
 */
import { existsSync, lstatSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { recordFileRead } from "../file-reads.ts";
import { ignoredFilesAt, ignoredTrackedFiles, repositoryRoot, trackedFiles, trackedFilesAt } from "../git.ts";
import { directoriesAbove } from "../paths.ts";

/** The repository's own ignore file, in its root. */
const IGNORE_FILE_NAME = ".repomapignore";
const DEFAULT_IGNORE_FILE = join(import.meta.dirname, "default.repomapignore");
const TEST_FILE_NAMES = [/\.test\./, /\.spec\./, /_test\./, /^test_.*\.py$/];
const TEST_FOLDER_NAMES = new Set(["test", "tests", "__tests__"]);
// Left out of the map: a render committed there must not change the next read
const DOCUMENTATION_FOLDER = ".docs/";
const RENDERED_MODULE_MAP_PATH = ".docs/module-map.md";
const RENDERED_PAGES_FOLDER = ".docs/map/";

/** Whether the repository-relative POSIX `path` is a file the map render writes at its default location. */
export function isRenderedPath(path: string): boolean {
  return path === RENDERED_MODULE_MAP_PATH || path.startsWith(RENDERED_PAGES_FOLDER);
}

/** Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder. */
export function isDocumentationPath(path: string): boolean {
  return path.startsWith(DOCUMENTATION_FOLDER);
}

/** Root-relative sorted paths; a folder ends in "/". */
export interface ModuleTree {
  readonly paths: readonly string[];
  /** Tracked files left out of the map, and the folders that hold nothing else. */
  readonly excluded: readonly string[];
}

/** Folders above `files`, each with a trailing '/'. */
function foldersAbove(files: string[]): Set<string> {
  const folders = new Set<string>();
  for (const file of files) {
    for (const directory of directoriesAbove(file).slice(1)) folders.add(`${directory}/`);
  }
  return folders;
}

function ownIgnoreFiles(root: string): string[] {
  const ignoreFile = join(root, IGNORE_FILE_NAME);
  recordFileRead(ignoreFile);
  return existsSync(ignoreFile) ? [ignoreFile] : [];
}

/** The git directory of the checkout at `root`: `.git/`, or where the `.git` file of a linked worktree points. */
function gitDirectoryOf(root: string): string {
  const gitEntry = join(root, ".git");
  const isPointer = lstatSync(gitEntry, { throwIfNoEntry: false })?.isFile() ?? false;
  if (!isPointer) return gitEntry;
  recordFileRead(gitEntry);
  const gitDirectory = /^gitdir: (.+)$/m.exec(readFileSync(gitEntry, "utf8"))?.[1];
  return resolve(root, gitDirectory?.trim() ?? gitEntry);
}

/** Records, as `recordFileRead` does, that the history of HEAD is about to be read: git's reflog changes with every move of HEAD. */
export async function recordHistoryRead(repositoryDir: string): Promise<void> {
  const root = await repositoryRoot(repositoryDir);
  recordFileRead(join(gitDirectoryOf(root), "logs", "HEAD"));
}

/** Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. */
export function isTestFile(file: string): boolean {
  const segments = file.split("/");
  const fileName = segments.at(-1) ?? "";
  const hasTestName = TEST_FILE_NAMES.some((pattern) => pattern.test(fileName));
  const isInTestFolder = segments.slice(0, -1).some((segment) => TEST_FOLDER_NAMES.has(segment));
  return hasTestName || isInTestFolder;
}

function moduleTreeOf(files: string[], ignoredFiles: Iterable<string>): ModuleTree {
  const ignored = new Set([...files.filter(isTestFile), ...files.filter(isDocumentationPath), ...ignoredFiles]);

  const keptFiles = files.filter((file) => !ignored.has(file));
  const keptFolders = foldersAbove(keptFiles);
  const paths = [...keptFiles, ...keptFolders].sort();

  const ignoredList = [...ignored];
  const emptiedFolders = [...foldersAbove(ignoredList)].filter((folder) => !keptFolders.has(folder));
  const excluded = [...ignoredList, ...emptiedFolders].sort();
  return { paths, excluded };
}

/** The module tree of the files in the index. */
export async function readTree(repositoryDir: string): Promise<ModuleTree> {
  const root = await repositoryRoot(repositoryDir);
  recordFileRead(join(gitDirectoryOf(root), "index"));
  const ignoreFiles = [DEFAULT_IGNORE_FILE, ...ownIgnoreFiles(root)];
  const [files, ignoredFiles] = await Promise.all([trackedFiles(root), ignoredTrackedFiles(root, ignoreFiles)]);
  return moduleTreeOf(files, ignoredFiles);
}

/**
 * The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can
 * reach code through a fixture or a generated file. Those of the index, or of `commit`.
 */
export async function readGraphFiles(repositoryDir: string, commit?: string): Promise<string[]> {
  const { files, ignoredPaths } =
    commit === undefined ? await graphCandidatesInIndex(repositoryDir) : await graphCandidatesAt(repositoryDir, commit);
  const ignoredFiles = new Set(ignoredPaths);
  return files.filter((file) => !isDocumentationPath(file) && !ignoredFiles.has(file)).sort();
}

async function graphCandidatesInIndex(repositoryDir: string): Promise<{ files: string[]; ignoredPaths: string[] }> {
  const root = await repositoryRoot(repositoryDir);
  const [files, ignoredPaths] = await Promise.all([trackedFiles(root), ignoredTrackedFiles(root, ownIgnoreFiles(root))]);
  return { files, ignoredPaths };
}

async function graphCandidatesAt(repositoryDir: string, commit: string): Promise<{ files: string[]; ignoredPaths: string[] }> {
  const files = await trackedFilesAt(repositoryDir, commit);
  // Matching a commit's ignore file costs a temporary git index
  const ignoredPaths = files.includes(IGNORE_FILE_NAME)
    ? await ignoredFilesAt(repositoryDir, commit, IGNORE_FILE_NAME, null)
    : [];
  return { files, ignoredPaths };
}

/** The module tree of the files of `commit`, by the `.repomapignore` of that commit. */
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree> {
  const [files, ignoredFiles] = await Promise.all([
    trackedFilesAt(repositoryDir, commit),
    ignoredFilesAt(repositoryDir, commit, IGNORE_FILE_NAME, DEFAULT_IGNORE_FILE),
  ]);
  return moduleTreeOf(files, ignoredFiles);
}

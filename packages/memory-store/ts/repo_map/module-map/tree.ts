/**
 * The tree of the module map: every tracked file and its folders, minus test files, submodules and ignored files.
 *
 * - Consumes the git helpers of ts/git.ts; provides ModuleTree, readTree (index and disk), readTreeAt (a commit) and
 *   the ignore file's name to ts/notes/kept-snapshot.ts, which watches what readTree reads
 * - Both reads apply one rule; they differ only in where the files and the ignored files come from
 * - Ignored files: what default.repomapignore (every repository) and the repository's own .repomapignore exclude; the own
 *   one is read last, so its `!pattern` brings a file back
 * - A folder path ends in '/'; all paths are root-relative and sorted
 * - The `.docs/` folder (isDocumentationPath; the default render location included) is no part of the map: left out like
 *   ignored files, so hand-written docs and a committed render never change any read
 * - readGraphFiles: the files of the import graph of ts/affected-tests.ts, test files kept and the defaults not applied, since
 *   a test may reach code through a fixture or generated file; it never
 *   changes what readTree and readTreeAt answer, so test files stay out of the map
 */
import { existsSync } from "node:fs";
import { join } from "node:path";
import { directoriesAbove } from "../analysis/languages/unit.ts";
import { ignoredFilesAt, ignoredTrackedFiles, repositoryRoot, trackedFiles, trackedFilesAt } from "../git.ts";

/** The repository's own ignore file, in its root. */
export const IGNORE_FILE_NAME = ".repomapignore";
const DEFAULT_IGNORE_FILE = join(import.meta.dirname, "default.repomapignore");
const TEST_FILE_NAMES = [/\.test\./, /\.spec\./, /_test\./, /^test_.*\.py$/];
const TEST_FOLDER_NAMES = new Set(["test", "tests", "__tests__"]);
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

export interface ModuleTree {
  paths: string[];
  excluded: string[];
}

/** Folders above `files`, each with a trailing '/'. */
function foldersAbove(files: string[]): Set<string> {
  const folders = new Set<string>();
  for (const file of files) {
    for (const directory of directoriesAbove(file).slice(1)) folders.add(`${directory}/`);
  }
  return folders;
}

/** The .repomapignore of the repository at `root`, as a list: empty when it has none. */
function ownIgnoreFiles(root: string): string[] {
  const ignoreFile = join(root, IGNORE_FILE_NAME);
  return existsSync(ignoreFile) ? [ignoreFile] : [];
}

/** Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. */
export function isTestFile(file: string): boolean {
  const segments = file.split("/");
  const fileName = segments.at(-1) ?? "";
  const hasTestName = TEST_FILE_NAMES.some((pattern) => pattern.test(fileName));
  const isInTestFolder = segments.slice(0, -1).some((segment) => TEST_FOLDER_NAMES.has(segment));
  return hasTestName || isInTestFolder;
}

/** The module tree of `files`: test files, `.docs/` files and `ignoredFiles` out, folders they empty listed as excluded. */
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

/** Read the whole repository's module tree from the index. */
export async function readTree(repositoryDir: string): Promise<ModuleTree> {
  const root = await repositoryRoot(repositoryDir);
  const ignoreFiles = [DEFAULT_IGNORE_FILE, ...ownIgnoreFiles(root)];
  const [files, ignoredFiles] = await Promise.all([trackedFiles(root), ignoredTrackedFiles(root, ignoreFiles)]);
  return moduleTreeOf(files, ignoredFiles);
}

/** Every file of the index minus `.docs/` files and what the repository's .repomapignore excludes, test files included, sorted. */
export async function readGraphFiles(repositoryDir: string): Promise<string[]> {
  const root = await repositoryRoot(repositoryDir);
  const [files, ignoredPaths] = await Promise.all([trackedFiles(root), ignoredTrackedFiles(root, ownIgnoreFiles(root))]);
  const ignoredFiles = new Set(ignoredPaths);
  return files.filter((file) => !isDocumentationPath(file) && !ignoredFiles.has(file)).sort();
}

/** The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. */
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree> {
  const [files, ignoredFiles] = await Promise.all([
    trackedFilesAt(repositoryDir, commit),
    ignoredFilesAt(repositoryDir, commit, IGNORE_FILE_NAME, DEFAULT_IGNORE_FILE),
  ]);
  return moduleTreeOf(files, ignoredFiles);
}

/**
 * The tree of the module map: every tracked file and its folders, minus test files and what .repomapignore excludes.
 *
 * - Consumes the git helpers of ts/git.ts; provides ModuleTree, readTree (index and disk) and readTreeAt (a commit)
 * - Both reads apply one rule; they differ only in where the files and the ignored files come from
 * - A folder path ends in '/'; all paths are root-relative and sorted
 * - The `.docs/` folder (isDocumentationPath; the default render location included) is no part of the map: left out like
 *   ignored files, so hand-written docs and a committed render never change any read
 * - readGraphFiles: the files of the import graph of ts/affected-tests.ts, the same rule but test files kept; it never
 *   changes what readTree and readTreeAt answer, so test files stay out of the map
 */
import { existsSync } from "node:fs";
import { join } from "node:path";
import { ignoredFilesAt, ignoredTrackedFiles, repositoryRoot, trackedFiles, trackedFilesAt } from "../git.ts";

const IGNORE_FILE_NAME = ".repomapignore";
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
    const segments = file.split("/").slice(0, -1);
    for (let depth = 1; depth <= segments.length; depth++) {
      folders.add(`${segments.slice(0, depth).join("/")}/`);
    }
  }
  return folders;
}

async function readIgnoredFiles(root: string): Promise<Set<string>> {
  const ignoreFile = join(root, IGNORE_FILE_NAME);
  if (!existsSync(ignoreFile)) return new Set();
  return new Set(await ignoredTrackedFiles(root, ignoreFile));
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

/** The tracked files of the index and those .repomapignore excludes. */
async function readIndexFiles(repositoryDir: string): Promise<{ files: string[]; ignoredFiles: Set<string> }> {
  const root = await repositoryRoot(repositoryDir);
  const [files, ignoredFiles] = await Promise.all([trackedFiles(root), readIgnoredFiles(root)]);
  return { files, ignoredFiles };
}

/** Read the whole repository's module tree from the index. */
export async function readTree(repositoryDir: string): Promise<ModuleTree> {
  const { files, ignoredFiles } = await readIndexFiles(repositoryDir);
  return moduleTreeOf(files, ignoredFiles);
}

/** Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted. */
export async function readGraphFiles(repositoryDir: string): Promise<string[]> {
  const { files, ignoredFiles } = await readIndexFiles(repositoryDir);
  return files.filter((file) => !isDocumentationPath(file) && !ignoredFiles.has(file)).sort();
}

/** The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. */
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree> {
  const [files, ignoredFiles] = await Promise.all([
    trackedFilesAt(repositoryDir, commit),
    ignoredFilesAt(repositoryDir, commit, IGNORE_FILE_NAME),
  ]);
  return moduleTreeOf(files, ignoredFiles);
}

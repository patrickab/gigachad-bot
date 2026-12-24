/**
 * The git helpers of repo-map: the only place that starts a git process.
 *
 * - Every helper reads only and throws on a failing git call
 * - Commit-based helpers speak in paths relative to the repository root
 * - `trackedFiles` and `trackedFilesAt` never answer a path inside `.repo-map/` of the top-level, a directory an earlier
 *   `repo-map init` may have left behind, so its files never show in the map; `trackedFiles` is only called
 *   with the top-level, so its paths are top-level-relative
 * - Neither answers a submodule: git tracks it as a commit of another repository, not as a file
 * - Reading at a commit (ignoredFilesAt, fileContentsAt, fileBytesAt) never writes the repository's index, working tree or refs,
 *   and starts a number of git processes that does not depend on the number of paths
 * - changedPathsSince compares a commit with the working tree (not the index) and adds the untracked files git does not ignore
 * - changedPathsByCommit reads the history of HEAD without merges, whose changes their own commits already show
 * - fileBytesAt answers regular files only: a symlink's blob is its link text, which the disk read never gives
 */
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

/** The top-level directory an earlier `repo-map init` left a store in; kept out of every file set. */
const LEFT_OVER_STORE_DIRECTORY = ".repo-map";

/** Stands before the paths of each commit in the output of `git log`. */
const COMMIT_MARKER = "\x01";

const NEWLINE_BYTE = 0x0a;
const BATCH_FORMAT = "%(objectmode) %(objecttype) %(objectsize)";
// A found object's header; a missing one reads `<request> missing` and has no content after it.
const BATCH_OBJECT_HEADER = /^(\d+) (\w+) (\d+)$/;
const SYMLINK_MODE = "120000";
const SUBMODULE_MODE = "160000";

interface GitInput {
  stdin?: string;
  env?: Record<string, string>;
}

/** Run git with `args` in `directory` and return its raw stdout bytes; throw on a non-zero exit. */
async function runGitBytes(directory: string, args: string[], input: GitInput = {}): Promise<Uint8Array> {
  const gitProcess = Bun.spawn(["git", ...args], {
    cwd: directory,
    stdin: input.stdin === undefined ? "ignore" : new Blob([input.stdin]),
    stdout: "pipe",
    stderr: "pipe",
    env: input.env === undefined ? undefined : { ...Bun.env, ...input.env },
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(gitProcess.stdout).arrayBuffer(),
    new Response(gitProcess.stderr).text(),
    gitProcess.exited,
  ]);
  if (exitCode !== 0) {
    throw new Error(`git ${args.join(" ")} failed in ${directory} (exit ${exitCode}): ${stderr.trim()}`);
  }
  return new Uint8Array(stdout);
}

/** Run git with `args` in `directory` and return its stdout as text; throw on a non-zero exit. */
async function runGit(directory: string, args: string[], input: GitInput = {}): Promise<string> {
  return new TextDecoder().decode(await runGitBytes(directory, args, input));
}

/** Split NUL-separated git output into its non-empty entries. */
function splitNul(output: string): string[] {
  return output.split("\0").filter((entry) => entry.length > 0);
}

/** Absolute top-level of the worktree containing `directory`. */
export async function repositoryRoot(directory: string): Promise<string> {
  const output = await runGit(directory, ["rev-parse", "--show-toplevel"]);
  return output.trim();
}

const isInLeftOverStoreDirectory = (path: string): boolean => path.startsWith(`${LEFT_OVER_STORE_DIRECTORY}/`);

/** Answer the top-level-relative `paths` without those inside the left-over `.repo-map/`. */
const withoutLeftOverStoreFiles = (paths: string[]): string[] => paths.filter((path) => !isInLeftOverStoreDirectory(path));

/** The paths of `git ls-files --stage` or `git ls-tree` entries (`<mode> ...<TAB><path>`) that are no submodule. */
function filePathsOf(entries: string[]): string[] {
  return entries.filter((entry) => !entry.startsWith(`${SUBMODULE_MODE} `)).map((entry) => entry.slice(entry.indexOf("\t") + 1));
}

/** Tracked files of the index, relative to `repositoryDir`, without submodules and left-over store files. */
export async function trackedFiles(repositoryDir: string): Promise<string[]> {
  return withoutLeftOverStoreFiles(filePathsOf(splitNul(await runGit(repositoryDir, ["ls-files", "-z", "--stage"]))));
}

/** Tracked paths of the index matching the gitignore patterns of `ignoreFiles` (absolute; must exist); a later file overrules an earlier one. */
export async function ignoredTrackedFiles(repositoryDir: string, ignoreFiles: string[], env?: Record<string, string>): Promise<string[]> {
  if (ignoreFiles.length === 0) return [];
  const excludeArguments = ignoreFiles.map((ignoreFile) => `--exclude-from=${ignoreFile}`);
  return splitNul(await runGit(repositoryDir, ["ls-files", "-z", "-c", "-i", ...excludeArguments], { env }));
}

/** File paths of the tree of `commit`, relative to the repository root, without submodules and left-over store files. */
export async function trackedFilesAt(repositoryDir: string, commit: string): Promise<string[]> {
  return withoutLeftOverStoreFiles(filePathsOf(splitNul(await runGit(repositoryDir, ["ls-tree", "-r", "--full-tree", "-z", commit]))));
}

/**
 * Files of the tree of `commit` that match the gitignore patterns of `defaultIgnoreFile` (absolute, on disk) or of the
 * file `ignoreFilePath` of that same tree, which overrules the defaults and may be missing.
 */
export async function ignoredFilesAt(
  repositoryDir: string,
  commit: string,
  ignoreFilePath: string,
  defaultIgnoreFile: string,
): Promise<string[]> {
  const ignoreFileContents = await fileContentsAt(repositoryDir, commit, [ignoreFilePath]);
  const patterns = ignoreFileContents.get(ignoreFilePath);
  const root = await repositoryRoot(repositoryDir);
  // A temporary index holds the commit's tree, so git matches the patterns without touching the repository's index.
  const scratchDir = mkdtempSync(join(tmpdir(), "repo-map-index-"));
  try {
    const ignoreFile = join(scratchDir, "ignore");
    writeFileSync(ignoreFile, patterns ?? "");
    const env = { GIT_INDEX_FILE: join(scratchDir, "index") };
    await runGit(root, ["read-tree", commit], { env });
    return await ignoredTrackedFiles(root, [defaultIgnoreFile, ignoreFile], env);
  } finally {
    rmSync(scratchDir, { recursive: true, force: true });
  }
}

/** The content of each of `paths` in the tree of `commit` as text; a path that is no file of the tree has no entry (see fileBytesAt). */
export async function fileContentsAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, string>> {
  const decoder = new TextDecoder();
  const bytesByPath = await fileBytesAt(repositoryDir, commit, paths);
  return new Map([...bytesByPath].map(([path, bytes]) => [path, decoder.decode(bytes)]));
}

/** The bytes of each of `paths` in the tree of `commit`; a path that is no regular file of the tree (missing, a submodule, a symlink) has no entry. Paths with a newline are skipped: they break the line protocol of `cat-file --batch`. */
export async function fileBytesAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, Uint8Array>> {
  const tree = (await runGit(repositoryDir, ["rev-parse", "--verify", `${commit}^{tree}`])).trim();
  const requestablePaths = paths.filter((path) => !path.includes("\n"));
  if (requestablePaths.length === 0) return new Map();
  const requests = requestablePaths.map((path) => `${tree}:${path}\n`).join("");
  const output = await runGitBytes(repositoryDir, ["cat-file", `--batch=${BATCH_FORMAT}`], { stdin: requests });
  return parseBlobBytes(output, requestablePaths);
}

/** The regular file bytes of `git cat-file --batch` output, keyed by the path each answer was requested for. */
function parseBlobBytes(output: Uint8Array, paths: readonly string[]): Map<string, Uint8Array> {
  const decoder = new TextDecoder();
  const contents = new Map<string, Uint8Array>();
  let offset = 0;
  for (const path of paths) {
    const headerEnd = output.indexOf(NEWLINE_BYTE, offset);
    const header = BATCH_OBJECT_HEADER.exec(decoder.decode(output.subarray(offset, headerEnd)));
    offset = headerEnd + 1;
    if (header === null) continue;
    const [, mode, objectType, sizeText] = header;
    const contentEnd = offset + Number(sizeText);
    const isRegularFile = objectType === "blob" && mode !== SYMLINK_MODE;
    if (isRegularFile) contents.set(path, output.subarray(offset, contentEnd));
    offset = contentEnd + 1;
  }
  return contents;
}

/**
 * Every path whose content differs between `commit` and the working tree (added, changed, deleted; a rename is its old
 * and its new path), plus the untracked files git does not ignore; relative to the repository root, sorted, each once.
 */
export async function changedPathsSince(repositoryDir: string, commit: string): Promise<string[]> {
  const root = await repositoryRoot(repositoryDir);
  const verifiedCommit = (await runGit(root, ["rev-parse", "--verify", "--end-of-options", `${commit}^{commit}`])).trim();
  const [differing, untracked] = await Promise.all([
    runGit(root, ["diff", "--name-only", "--no-renames", "-z", verifiedCommit, "--"]),
    runGit(root, ["ls-files", "-z", "--others", "--exclude-standard"]),
  ]);
  return [...new Set([...splitNul(differing), ...splitNul(untracked)])].sort();
}

/** The paths each commit of HEAD's history changed (added, changed, deleted; a rename is its old and its new path), without merges, in no promised order; relative to the repository root. */
export async function changedPathsByCommit(repositoryDir: string): Promise<string[][]> {
  const root = await repositoryRoot(repositoryDir);
  const format = `--format=tformat:${COMMIT_MARKER}`;
  const output = await runGit(root, ["-c", "log.showRoot=true", "log", "--no-merges", "--no-renames", "--name-only", "-z", format]);
  const commits: string[][] = [];
  for (const entry of splitNul(output)) {
    if (entry === COMMIT_MARKER) commits.push([]);
    // git puts a newline between a commit's header and its first path.
    else commits.at(-1)?.push(entry.replace(/^\n/, ""));
  }
  return commits;
}

/** Full 40-character sha of HEAD. */
export async function headCommit(repositoryDir: string): Promise<string> {
  const output = await runGit(repositoryDir, ["rev-parse", "--verify", "HEAD"]);
  return output.trim();
}

/** Primary checkout of the repository `directory` belongs to, also from a linked worktree. */
export async function primaryCheckoutDir(directory: string): Promise<string> {
  const output = await runGit(directory, ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
  return dirname(output.trim());
}

/** Memory-store name of the repository: the primary checkout's directory name. */
export async function repoStoreName(directory: string): Promise<string> {
  return basename(await primaryCheckoutDir(directory));
}

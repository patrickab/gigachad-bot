// The project place (contract `places`): which `.agents/place.md` applies to a cwd, read as committed on the default branch.
// Reads only through git (never the working tree's file content), parses nothing and never writes; `resolvePlace.ts` uses it.
// - Default branch: the one `origin/HEAD` names, else `main`, else `master`; its commit is the local branch, else `origin/<name>`
// - "Nearest folder" is decided on that commit's tree, so uncommitted or other-branch files never count
// - A linked worktree shares its main checkout's refs and so resolves alike; paths answered are the worktree's own
// - A default branch whose ref or commit is damaged is `unreadable`, never an absent branch
// - Git runs with `LC_ALL=C` because "not a repo" and a broken ref are told apart from other results by their message
import { isAbsolute, join, relative, sep } from "node:path";
import { PlaceError } from "./types";

export type CommittedFile = {
  /** Absolute path of the file in the checkout that holds `cwd` (a worktree: the worktree's). */
  path: string;
  /** Top level of that checkout. */
  repoRoot: string;
  /** The default branch commit read. */
  commit: string;
  text: string;
};

const PLACE_FILE_IN_FOLDER = ".agents/place.md";
const FALLBACK_DEFAULT_BRANCHES = ["main", "master"];
/** Messages of a cwd that is in no checkout: missing, outside any repo, inside a bare repo or a `.git` dir. */
const OUTSIDE_CHECKOUT_MESSAGES = ["cannot change to", "not a git repository", "must be run in a work tree"];
/** Git's warning for a damaged ref, which it otherwise answers like an absent one. */
const BROKEN_REF_MESSAGE = "ignoring broken ref";
/** Variables that would point git at another repository than the one holding `-C`'s directory. */
const REPOSITORY_LOCATION_VARIABLES = [
  "GIT_DIR",
  "GIT_WORK_TREE",
  "GIT_COMMON_DIR",
  "GIT_INDEX_FILE",
  "GIT_OBJECT_DIRECTORY",
  "GIT_ALTERNATE_OBJECT_DIRECTORIES",
  "GIT_NAMESPACE",
];

/** The nearest `.agents/place.md` from `cwd` upward (at most the repo root) on the default branch's tree; `null` when `cwd` is in no git repo, the repo has no default branch, or no folder up to the root has one there. Throws `PlaceError` `unreadable` when git fails otherwise. */
export async function findProjectPlaceFile(cwd: string): Promise<CommittedFile | null> {
  const checkout = await locateCheckout(cwd);
  if (!checkout) return null;
  const commit = await defaultBranchCommit(checkout.repoRoot);
  if (!commit) return null;

  const candidates = placeFilesUpward(checkout.cwdPrefix);
  const blobs = await committedBlobs(checkout.repoRoot, commit, candidates);
  const nearest = candidates.find((candidate) => blobs.has(candidate));
  if (!nearest) return null;

  return {
    path: join(checkout.repoRoot, nearest),
    repoRoot: checkout.repoRoot,
    commit,
    text: await readBlob(checkout.repoRoot, blobs.get(nearest)!),
  };
}

/** The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there. */
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null> {
  const pathInRepo = relative(repoRoot, absolutePath);
  const isAboveRepoRoot = pathInRepo === ".." || pathInRepo.startsWith(`..${sep}`);
  const isUnderRepoRoot = pathInRepo !== "" && !isAboveRepoRoot && !isAbsolute(pathInRepo);
  if (!isUnderRepoRoot) throw new Error(`readCommittedFile: ${absolutePath} is not a file under ${repoRoot}`);

  const blobs = await committedBlobs(repoRoot, commit, [pathInRepo]);
  const blob = blobs.get(pathInRepo);
  return blob ? readBlob(repoRoot, blob) : null;
}

type Checkout = { repoRoot: string; cwdPrefix: string };

/** The checkout holding `cwd` and `cwd`'s folder relative to its top level (`""` or ending in `/`). */
async function locateCheckout(cwd: string): Promise<Checkout | null> {
  const result = await runGit(cwd, ["rev-parse", "--show-toplevel", "--show-prefix"]);
  if (result.exitCode !== 0) {
    const isOutsideCheckout = OUTSIDE_CHECKOUT_MESSAGES.some((message) => result.stderr.includes(message));
    if (isOutsideCheckout) return null;
    throw unreadable(cwd, result);
  }
  const [repoRoot, cwdPrefix = ""] = result.stdout.split("\n");
  return { repoRoot: repoRoot!, cwdPrefix };
}

/** The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else origin/<name>. The one rule every consumer uses. */
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null> {
  const branchNames = [...new Set([...(await originHeadBranch(repoRoot)), ...FALLBACK_DEFAULT_BRANCHES])];
  for (const branch of branchNames) {
    const commit =
      (await commitOf(repoRoot, `refs/heads/${branch}`)) ??
      (await commitOf(repoRoot, `refs/remotes/origin/${branch}`));
    if (commit) return { branch, commit };
  }
  return null;
}

/** The commit of the repo's default branch (`defaultBranch`'s rule). */
async function defaultBranchCommit(repoRoot: string): Promise<string | null> {
  return (await defaultBranch(repoRoot))?.commit ?? null;
}

/** The branch `refs/remotes/origin/HEAD` names, as a list of zero or one name. */
async function originHeadBranch(repoRoot: string): Promise<string[]> {
  const remoteBranchPrefix = "refs/remotes/origin/";
  const result = await runGit(repoRoot, ["symbolic-ref", "-q", "refs/remotes/origin/HEAD"]);
  const isUnset = result.exitCode === 1;
  if (isUnset) return [];
  if (result.exitCode !== 0) throw unreadable(repoRoot, result);
  const target = result.stdout.trim();
  return target.startsWith(remoteBranchPrefix) ? [target.slice(remoteBranchPrefix.length)] : [];
}

async function commitOf(repoRoot: string, ref: string): Promise<string | null> {
  // Without `^{commit}`: peeling answers a missing commit object like an absent ref.
  const result = await runGit(repoRoot, ["rev-parse", "-q", "--verify", ref]);
  const isAbsent = result.exitCode === 1 && !result.stderr.includes(BROKEN_REF_MESSAGE);
  if (isAbsent) return null;
  if (result.exitCode !== 0) throw unreadable(repoRoot, result);
  return result.stdout.trim();
}

/** The place file paths (relative to the repo root) from the cwd's folder up to the root, nearest first. */
function placeFilesUpward(cwdPrefix: string): string[] {
  const folders = cwdPrefix.split("/").filter(Boolean);
  const candidates: string[] = [];
  for (let depth = folders.length; depth >= 0; depth--) {
    candidates.push([...folders.slice(0, depth), PLACE_FILE_IN_FOLDER].join("/"));
  }
  return candidates;
}

/** The blob id of each of `pathsInRepo` that is a file in `commit`'s tree; absent paths have no entry. */
async function committedBlobs(repoRoot: string, commit: string, pathsInRepo: string[]): Promise<Map<string, string>> {
  const result = await runGit(repoRoot, [
    "--literal-pathspecs",
    "ls-tree",
    "-z",
    "--full-tree",
    "--format=%(objecttype) %(objectname) %(path)",
    commit,
    "--",
    ...pathsInRepo,
  ]);
  if (result.exitCode !== 0) throw unreadable(repoRoot, result);

  const blobs = new Map<string, string>();
  for (const entry of result.stdout.split("\0").filter(Boolean)) {
    const [objectType, objectName, ...pathParts] = entry.split(" ");
    if (objectType === "blob") blobs.set(pathParts.join(" "), objectName!);
  }
  return blobs;
}

async function readBlob(repoRoot: string, blob: string): Promise<string> {
  const result = await runGit(repoRoot, ["cat-file", "blob", blob]);
  if (result.exitCode !== 0) throw unreadable(repoRoot, result);
  return result.stdout;
}

type GitResult = { exitCode: number; stdout: string; stderr: string };

async function runGit(directory: string, args: string[]): Promise<GitResult> {
  const environment: Record<string, string | undefined> = { ...process.env, LC_ALL: "C" };
  for (const variable of REPOSITORY_LOCATION_VARIABLES) delete environment[variable];
  const child = Bun.spawn(["git", "-C", directory, ...args], { env: environment, stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  return { exitCode, stdout, stderr };
}

function unreadable(path: string, result: GitResult): PlaceError {
  return new PlaceError("unreadable", path, [`git failed (exit ${result.exitCode}): ${result.stderr.trim()}`]);
}

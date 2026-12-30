/**
 * Git facts a factory task needs, as thin calls over the command runner (`Exec`).
 * - Nothing here but `removeUntracked` writes the checkout's own index or its files: staging goes through a scratch
 *   index. `removeUntracked` leaves ignored files alone
 * - `removeWorktree` is the only code that runs `git worktree remove`: every removal drops the package snapshots first
 */
import { existsSync, realpathSync, statSync } from "node:fs";
import { copyFile, mkdtemp, rm, stat, utimes } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import type { Exec } from "./run.ts";
import { onPath } from "./spawn.ts";
import { FactoryError, outputTail } from "./util.ts";

/** Upper bound of what one git call may print: path lists and file contents, never a whole patch. */
const GIT_STDOUT_MAX_CHARS = 4_000_000;
/** What a diff keeps of its patch. The review caps it again, far lower. */
const PATCH_KEEP_CHARS = 1_000_000;
/** `git patch-id` prints the id (40 hex), a space and a commit id. */
const PATCH_ID_CHARS = 40;
/** How many commit subjects `commitSubjects` names. */
const SUBJECTS_SHOWN = 20;

/** The changelog a landing writes into its commit. */
export const CHANGELOG_FILE = "CHANGELOG.md";

/** The factory's configuration of a repository, read from its commits (`config.ts`). */
export const CONFIG_PATH = "factory.yaml";

/** Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run `hooks.after_merge`. */
export const LOCKFILES = ["uv.lock", "package-lock.json", "bun.lock", "bun.lockb"];

/** Stdout of `git <args>` in `cwd`, trimmed. Throws with the end of the output when git fails, with the exit code when it printed nothing. */
export async function git(exec: Exec, cwd: string, args: string[], env?: Record<string, string>): Promise<string> {
  const result = await exec(["git", ...args], { cwd, env, maxStdoutChars: GIT_STDOUT_MAX_CHARS });
  if (result.exitCode !== 0 || result.killed) {
    const isSilentExit = !result.killed && result.output.trim() === "";
    throw new Error(`git ${args.join(" ")}: ${isSilentExit ? `exit ${result.exitCode} without output` : outputTail(result.output)}`);
  }
  if (result.stdoutTruncated) throw new Error(`git ${args.join(" ")}: more than ${GIT_STDOUT_MAX_CHARS} characters of output`);
  return result.stdout.trim();
}

/** The names of the repository's local branches. */
export async function localBranches(exec: Exec, cwd: string): Promise<string[]> {
  const refs = (await git(exec, cwd, ["for-each-ref", "--format=%(refname:short)", "refs/heads"])).split("\n");
  return refs.filter((name) => name !== "");
}

/** Git's own limit on a ref name's length is far below this. */
const BRANCH_NAME_MAX_CHARS = 1000;

/** The short name of the branch checked out in `cwd`: a linked worktree answers its own. */
export async function checkedOutBranch(exec: Exec, cwd: string | undefined): Promise<string> {
  if (cwd === undefined) throw new FactoryError("invalid", "the call has no cwd to read the checked-out branch from");
  const result = await exec(["git", "symbolic-ref", "--quiet", "--short", "HEAD"], { cwd, maxStdoutChars: BRANCH_NAME_MAX_CHARS });
  if (result.exitCode !== 0) throw new FactoryError("refused", `${cwd} has no branch checked out; check out the branch the work lands on`);
  return result.stdout.trim();
}

export function nulList(text: string): string[] {
  return text.split("\0").filter((path) => path !== "");
}

const FACTORY_PACKAGE = "agent-factory";
const MANIFEST_DEPTH = /^(?:[^/]+\/){0,2}package\.json$/;

/**
 * The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named
 * `agent-factory` (a monorepo, e.g. `packages/agent-factory`), else `""`: the repository's root is the factory.
 */
export async function factoryPackageDir(exec: Exec, repo: string, commit: string): Promise<string> {
  const files = nulList(await git(exec, repo, ["ls-tree", "-r", "-z", "--name-only", commit]));
  const manifests = files.filter((path) => MANIFEST_DEPTH.test(path)).sort((a, b) => a.split("/").length - b.split("/").length);
  for (const manifest of manifests) {
    const text = await git(exec, repo, ["show", `${commit}:${manifest}`]);
    const name = (() => {
      try {
        return (JSON.parse(text) as { name?: unknown }).name;
      } catch {
        return undefined;
      }
    })();
    if (name === FACTORY_PACKAGE) return manifest === "package.json" ? "" : manifest.slice(0, -"/package.json".length);
  }
  return "";
}

interface Manifest {
  name?: string;
  workspaces?: string[];
  dependencies?: Record<string, string>;
}

async function manifestAt(exec: Exec, repo: string, commit: string, dir: string): Promise<Manifest> {
  const path = dir === "" ? "package.json" : `${dir}/package.json`;
  return JSON.parse(await git(exec, repo, ["show", `${commit}:${path}`])) as Manifest;
}

/** The folder of every workspace member of `commit`, by package name. A pattern is a folder or `<folder>/*`. */
async function workspaceMemberDirs(exec: Exec, repo: string, commit: string): Promise<Map<string, string>> {
  const patterns = (await manifestAt(exec, repo, commit, "")).workspaces ?? [];
  const isMember = (dir: string) => patterns.some((pattern) => (pattern.endsWith("/*") ? dirname(dir) === pattern.slice(0, -2) : dir === pattern));
  const files = nulList(await git(exec, repo, ["ls-tree", "-r", "-z", "--name-only", commit]));
  const dirs = files.filter((path) => basename(path) === "package.json").map((path) => dirname(path)).filter(isMember);
  const named = await Promise.all(dirs.map(async (dir) => [(await manifestAt(exec, repo, commit, dir)).name, dir] as const));
  return new Map(named.flatMap(([name, dir]) => (name === undefined ? [] : [[name, dir]])));
}

/**
 * The folders the factory in `packageDir` runs on, as `commit` declares them: its own and those of its `workspace:*`
 * dependencies, and theirs in turn. Only `.` when the factory is the repository's root.
 */
export async function releasedDirs(exec: Exec, repo: string, commit: string, packageDir: string): Promise<string[]> {
  if (packageDir === "") return ["."];
  const memberDirs = await workspaceMemberDirs(exec, repo, commit);
  const dirs = new Set([packageDir]);
  // A set's iteration also visits what is added during it
  for (const dir of dirs) {
    const { dependencies = {} } = await manifestAt(exec, repo, commit, dir);
    for (const [name, version] of Object.entries(dependencies)) {
      if (!version.startsWith("workspace:")) continue;
      const dependencyDir = memberDirs.get(name);
      if (dependencyDir === undefined) throw new Error(`${commit}: ${dir} depends on ${name}, which is no workspace member`);
      dirs.add(dependencyDir);
    }
  }
  return [...dirs];
}

/**
 * `git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting
 * paths. A `base` of null is every merge base git finds. `prefersOurs` takes `ours` where lines conflict.
 */
export async function mergeTrees(exec: Exec, cwd: string, base: string | null, ours: string, theirs: string, { prefersOurs = false } = {}): Promise<{ tree: string; conflicts: string[] }> {
  const preference = prefersOurs ? ["-X", "ours"] : [];
  const mergeBase = base === null ? [] : [`--merge-base=${base}`];
  const result = await exec(["git", "merge-tree", "--write-tree", "-z", "--name-only", "--no-messages", ...preference, ...mergeBase, ours, theirs], { cwd, maxStdoutChars: 4_000_000 });
  if (result.killed || (result.exitCode !== 0 && result.exitCode !== 1)) throw new Error(`git merge-tree: ${result.output.trim()}`);
  const [tree = "", ...paths] = nulList(result.stdout);
  return { tree, conflicts: result.exitCode === 1 ? [...new Set(paths)] : [] };
}

/**
 * The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting
 * paths. `mergeBase` (a commit or tree) replaces the merge bases git finds: two branches that both merged the same others
 * have several, and one of them alone would show changes both sides hold as conflicts.
 */
export async function mergeCommit(exec: Exec, cwd: string, ours: string, theirs: string, message: string, mergeBase?: string): Promise<{ commit: string | null; conflicts: string[] }> {
  const { tree, conflicts } = await mergeTrees(exec, cwd, mergeBase ?? null, ours, theirs);
  if (conflicts.length > 0) return { commit: null, conflicts };
  return { commit: await git(exec, cwd, ["commit-tree", "--no-gpg-sign", tree, "-p", ours, "-p", theirs, "-m", message]), conflicts: [] };
}

/**
 * The tree of `source` (a commit or tree) with `change` made to it in a scratch index: no worktree, index or branch is
 * touched. `change` runs git with `env`; `scratchDir` is removed afterwards.
 */
export async function changedTree(exec: Exec, repo: string, source: string, change: (env: Record<string, string>, scratchDir: string) => Promise<unknown>): Promise<string> {
  const scratchDir = await mkdtemp(join(tmpdir(), "factory-index-"));
  try {
    const env = { GIT_INDEX_FILE: join(scratchDir, "index") };
    await git(exec, repo, ["read-tree", source], env);
    await change(env, scratchDir);
    return await git(exec, repo, ["write-tree"], env);
  } finally {
    await rm(scratchDir, { recursive: true, force: true });
  }
}

/** `tree` with the file `path` as `source` (a commit or tree) holds it, without the file when `source` has none. */
export async function treeWithFileOf(exec: Exec, repo: string, tree: string, source: string, path: string): Promise<string> {
  return changedTree(exec, repo, tree, async (env) => {
    const entry = await git(exec, repo, ["ls-tree", source, "--", path]);
    const [mode, , object] = entry.split(/\s/);
    const staging = entry === "" ? ["--force-remove", "--", path] : ["--add", "--cacheinfo", `${mode},${object},${path}`];
    await git(exec, repo, ["update-index", ...staging], env);
  });
}

/**
 * The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
 * holds it, absent when `side` has none; every other file keeps its markers.
 */
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string> {
  if (!merged.conflicts.includes(CONFIG_PATH)) return merged.tree;
  return treeWithFileOf(exec, repo, merged.tree, side, CONFIG_PATH);
}

/**
 * A commit on `ours`, its only parent, of `theirs` merged in with the conflict markers left, and the conflicting files.
 * A `factory.yaml` in conflict is `ours`' whole. `mergeBase` as in `mergeTrees`.
 */
export async function mergeWithMarkers(exec: Exec, repo: string, ours: string, theirs: string, mergeBase: string | null = null): Promise<{ commit: string; conflicts: string[] }> {
  const merged = await mergeTrees(exec, repo, mergeBase, ours, theirs);
  const tree = await mergedTreeWithConfigOf(exec, repo, merged, ours);
  const message = `factory: ${theirs.slice(0, 12)} merged into ${ours.slice(0, 12)} with its conflict markers`;
  return { commit: await git(exec, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", ours, "-m", message]), conflicts: merged.conflicts };
}

/** `tree` with `paths` as `commit` has them, deleted ones included. */
export async function treeWithPathsOf(exec: Exec, repo: string, tree: string, commit: string, paths: readonly string[]): Promise<string> {
  return changedTree(exec, repo, tree, (env) => git(exec, repo, ["--literal-pathspecs", "reset", "--quiet", commit, "--", ...paths], env));
}

/**
 * The tree of `theirs` merged into the commit `ours` from `mergeBase` (as in `mergeTrees`), without a conflict: `ours`' lines where both
 * conflict, and `ours`' whole file where one side deleted it, which preferring lines does not settle.
 */
export async function mergePreferringOurs(exec: Exec, repo: string, mergeBase: string | null, ours: string, theirs: string): Promise<string> {
  const { tree, conflicts } = await mergeTrees(exec, repo, mergeBase, ours, theirs, { prefersOurs: true });
  return conflicts.length === 0 ? tree : treeWithPathsOf(exec, repo, tree, ours, conflicts);
}

/** Whether `source` (a commit or tree) holds the file `path`. */
export async function holdsFile(exec: Exec, repo: string, source: string, path: string): Promise<boolean> {
  return (await exec(["git", "cat-file", "-e", `${source}:${path}`], { cwd: repo })).exitCode === 0;
}

export type TaskGit = { branch: string; mainBranch: string; baseSha: string };

/** Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives). */
export async function primaryCheckout(exec: Exec, cwd: string): Promise<{ primary: string; gitDir: string }> {
  const gitDir = await git(exec, cwd, ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
  return { primary: dirname(gitDir), gitDir };
}

/**
 * `git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one
 * with a commit would be staged as a gitlink. Git lists both with a trailing slash.
 */
export async function addAllArgs(exec: Exec, root: string, env?: Record<string, string>): Promise<string[]> {
  const nested = nulList(await git(exec, root, ["ls-files", "--others", "--exclude-standard", "-z"], env)).filter((path) => path.endsWith("/"));
  return ["add", "-A", "--", ".", ...nested.map((path) => `:(exclude,literal)${path.slice(0, -1)}`)];
}

/**
 * `git add -u` arguments that leave out files deleted only on disk, so that they stay staged as they are. An unmerged
 * one has nothing staged: it is added, else `write-tree` fails on it.
 */
async function addTrackedArgs(exec: Exec, root: string, env: Record<string, string>): Promise<string[]> {
  const deleted = nulList(await git(exec, root, ["ls-files", "--deleted", "-z"], env));
  const unmerged = new Set(nulList(await git(exec, root, ["diff-files", "--diff-filter=U", "--name-only", "--relative", "-z"], env)));
  const kept = deleted.filter((path) => !unmerged.has(path));
  return ["add", "-u", "--", ".", ...kept.map((path) => `:(exclude,literal)${path}`)];
}

/**
 * Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out; under
 * `trackedOnly` exactly the files of its index, one deleted only on disk as staged. Staged in a scratch copy of its index: the checkout's own index stays as it is.
 */
export async function snapshotTree(exec: Exec, root: string, { trackedOnly = false } = {}): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "factory-index-"));
  try {
    const index = await git(exec, root, ["rev-parse", "--path-format=absolute", "--git-path", "index"]);
    const env = { GIT_INDEX_FILE: join(dir, "index") };
    // The copy keeps the index's mtime: git re-reads a file whose stat time is not older than the index ("racily
    // clean"); with a fresh mtime a same-size edit within that time slips through as unchanged.
    if (existsSync(index)) {
      await copyFile(index, env.GIT_INDEX_FILE);
      const { atime, mtime } = await stat(index);
      await utimes(env.GIT_INDEX_FILE, atime, mtime);
    }
    const addArgs = trackedOnly ? await addTrackedArgs(exec, root, env) : await addAllArgs(exec, root, env);
    await git(exec, root, addArgs, env);
    return await git(exec, root, ["write-tree"], env);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched. */
export async function snapshotCommit(exec: Exec, root: string, message: string, options?: { trackedOnly: boolean }): Promise<string> {
  const tree = await snapshotTree(exec, root, options);
  const head = await git(exec, root, ["rev-parse", "HEAD"]);
  return await git(exec, root, ["commit-tree", "--no-gpg-sign", tree, "-p", head, "-m", message]);
}

/**
 * The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one
 * commit, or the branch it merges into (`target`, `settings.branch`) does not exist. A task never runs in the
 * repository's main checkout: that tree is the user's.
 */
export async function taskGit(exec: Exec, cwd: string, target: string): Promise<TaskGit> {
  const lines = await git(exec, cwd, ["rev-parse", "--path-format=absolute", "--show-toplevel", "--git-dir", "--git-common-dir", "HEAD"]);
  const [toplevel, gitDir, commonDir, baseSha] = lines.split("\n");
  if (realpathSync(toplevel) !== realpathSync(cwd)) throw new Error(`${cwd} is not the root of its git checkout (${toplevel})`);
  if (gitDir === commonDir) throw new Error(`${cwd} is the repository's main checkout: a factory task runs in a git worktree of its own`);
  const branch = await git(exec, cwd, ["symbolic-ref", "--short", "HEAD"]);
  if ((await exec(["git", "rev-parse", "--verify", "--quiet", `refs/heads/${target}`], { cwd })).exitCode !== 0) {
    throw new Error(`the branch ${target} does not exist`);
  }
  if (branch === target) throw new Error(`the worktree is on ${target} itself: a task works on a branch of its own`);
  return { branch, mainBranch: target, baseSha };
}

/** The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. */
export async function commitSubjects(exec: Exec, repo: string, base: string, tip: string, files: readonly string[]): Promise<string> {
  const lines = (await git(exec, repo, ["log", "--no-merges", "--format=%s", `${base}..${tip}`, "--", ...files])).split("\n").filter(Boolean);
  const shown = lines.slice(0, SUBJECTS_SHOWN).map((subject) => `- ${subject}`);
  if (lines.length > SUBJECTS_SHOWN) shown.push(`- and ${lines.length - SUBJECTS_SHOWN} more`);
  return shown.length === 0 ? "- (none on these files)" : shown.join("\n");
}

/** Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise. */
export async function isAncestor(exec: Exec, root: string, ancestor: string, commit: string): Promise<boolean> {
  const result = await exec(["git", "merge-base", "--is-ancestor", ancestor, commit], { cwd: root });
  if (result.exitCode === 0 || result.exitCode === 1) return result.exitCode === 0 && !result.killed;
  throw new Error(`git merge-base --is-ancestor ${ancestor} ${commit}: ${outputTail(result.output)}`);
}

/** The latest commit both hold; null when their histories share none, as after a rewrite of one. */
export async function sharedCommit(exec: Exec, root: string, one: string, other: string): Promise<string | null> {
  const args = ["merge-base", one, other];
  const result = await exec(["git", ...args], { cwd: root, maxStdoutChars: GIT_STDOUT_MAX_CHARS });
  if (result.exitCode === 0) return result.stdout.trim();
  const isUnrelated = result.exitCode === 1 && !result.killed && result.output.trim() === "";
  if (isUnrelated) return null;
  throw new Error(`git ${args.join(" ")}: ${outputTail(result.output)}`);
}

/** Whether the repository still has `commit`, a hash or a ref. */
export async function isCommitPresent(exec: Exec, root: string, commit: string): Promise<boolean> {
  return (await exec(["git", "cat-file", "-e", `${commit}^{commit}`], { cwd: root })).exitCode === 0;
}

/** `mergesIn`: the commit a conflict task merges into its target branch; its `baseSha` holds that merge with the markers. */
type TaskBaseInput = Pick<TaskGit, "mainBranch" | "baseSha"> & { mergesIn?: string };

/** The latest commit of the target branch that `head` holds. */
export function heldTargetCommit(exec: Exec, root: string, { mainBranch }: Pick<TaskGit, "mainBranch">, head = "HEAD"): Promise<string> {
  return git(exec, root, ["merge-base", head, `refs/heads/${mainBranch}`]);
}

/**
 * The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the
 * target was merged into the branch. Null otherwise, also once rebased off it or pruned.
 */
export async function stackInHistory(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null> {
  const stack = task.baseSha;
  if (!stack) return null;
  const isOnTarget = await isAncestor(exec, root, stack, `refs/heads/${task.mainBranch}`).catch(async (error: unknown) => {
    // A stack commit a rebase left behind is unreachable and may be pruned. Asked only here: a git process per call.
    if (await isCommitPresent(exec, root, stack)) throw error;
    return null;
  });
  if (isOnTarget !== false) return null;
  return (await isAncestor(exec, root, stack, head)) ? stack : null;
}

/**
 * The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the
 * task's. Null once a merge brought in target commits it does not hold: the change then sits on those.
 */
export async function stackBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null> {
  const stack = await stackInHistory(exec, root, task, head);
  if (stack === null) return null;
  const targetInHead = await heldTargetCommit(exec, root, task, head);
  return (await isAncestor(exec, root, targetInHead, stack)) ? stack : null;
}

/**
 * What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit
 * in `head`'s history on top, the target's lines where both conflict. Against it the stack's changes are no change of
 * the branch, so only what the target itself holds of them stays.
 */
export async function targetMergeBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string> {
  const targetInHead = await heldTargetCommit(exec, root, task, head);
  const stack = await stackInHistory(exec, root, task, head);
  if (stack === null) return targetInHead;
  const targetInStack = await git(exec, root, ["merge-base", stack, targetInHead]);
  return (await mergeTrees(exec, root, targetInStack, targetInHead, stack, { prefersOurs: true })).tree;
}

/**
 * The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What
 * is in it is not the task's. The diff is taken against it, and `factory.yaml` and the role prompts are read from it.
 * A conflict task's merge base gets `mergesIn` merged in with its markers: what that commit brought is no change of the
 * task, also once its branch left the commit it started on.
 */
export async function taskBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string> {
  const stack = await stackBase(exec, root, task, head);
  if (stack !== null) return stack;
  const held = await heldTargetCommit(exec, root, task, head);
  const { mergesIn } = task;
  if (mergesIn === undefined || (await isAncestor(exec, root, mergesIn, held))) return held;
  return (await mergeWithMarkers(exec, root, held, mergesIn)).commit;
}

/** Whether the target branch holds commits the task branch does not build on yet. */
export async function targetMoved(exec: Exec, root: string, task: Pick<TaskGit, "mainBranch">): Promise<boolean> {
  return !(await isAncestor(exec, root, `refs/heads/${task.mainBranch}`, "HEAD"));
}

const GIT_OPERATIONS = ["MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"];

/** The git operations (merge, cherry-pick, revert, rebase) that are in progress in `root`, by their state path. */
async function operationsInProgress(exec: Exec, root: string): Promise<string[]> {
  const paths = await git(exec, root, ["rev-parse", "--path-format=absolute", ...GIT_OPERATIONS.flatMap((name) => ["--git-path", name])]);
  return GIT_OPERATIONS.filter((_name, index) => existsSync(paths.split("\n")[index]));
}

/** Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress. */
export async function assertCheckoutReady(exec: Exec, root: string, branch: string): Promise<void> {
  // First: a rebase in progress also detaches HEAD, and the operation is the useful thing to name.
  const operations = await operationsInProgress(exec, root);
  if (operations.length > 0) throw new Error(`a git operation is in progress in the task checkout (${operations.join(", ")})`);
  const current = await git(exec, root, ["rev-parse", "--abbrev-ref", "HEAD"]);
  if (current !== branch) throw new Error(`the task checkout is on ${current === "HEAD" ? "a detached HEAD" : current}, not on ${branch}`);
}

/** The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress. */
export async function rebaseInProgress(exec: Exec, root: string): Promise<string[] | null> {
  const operations = await operationsInProgress(exec, root);
  if (!operations.some((name) => name.startsWith("rebase-"))) return null;
  return nulList(await git(exec, root, ["diff", "--name-only", "--diff-filter=U", "-z"]));
}

/**
 * True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not
 * ignored (explicit: porcelain follows `status.showUntrackedFiles` and `git clean` does not).
 */
export async function worktreeChanges(exec: Exec, root: string, untracked: boolean): Promise<boolean> {
  return (await git(exec, root, ["status", "--porcelain", `--untracked-files=${untracked ? "normal" : "no"}`])) !== "";
}

/** Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay. */
export async function removeUntracked(exec: Exec, root: string): Promise<void> {
  await git(exec, root, ["clean", "-fdq"]);
}

/** Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop. */
export async function abortLeftoverRebase(exec: Exec, root: string): Promise<void> {
  const operations = await operationsInProgress(exec, root);
  if (operations.some((name) => name.startsWith("rebase-"))) await git(exec, root, ["rebase", "--abort"]);
}

export interface TaskDiff {
  /** What the diff is taken against, a commit or a tree. */
  base: string;
  /** Changed paths relative to the repo root. A rename lists both of its paths. */
  paths: string[];
  /** Source first, lockfiles last. Cut at a size no review reads. */
  patch: string;
}

/** The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch. */
export async function treeDiff(exec: Exec, root: string, base: string, tree: string): Promise<TaskDiff> {
  const paths = await diffPaths(exec, root, base, tree);
  // Fixed prefixes, plain non-ASCII paths and no external diff tool: the patch must not depend on the user's git config.
  const patchOf = async (pathspecs: string[]) => {
    const argv = ["git", "-c", "core.quotePath=false", "diff", "--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/", base, tree, "--", ...pathspecs];
    const result = await exec(argv, { cwd: root, maxStdoutChars: PATCH_KEEP_CHARS });
    if (result.exitCode !== 0 || result.killed) throw new Error(`git diff: ${outputTail(result.output)}`);
    return result.stdout;
  };
  const source = await patchOf([".", ...LOCKFILES.map((name) => `:(exclude,glob)**/${name}`)]);
  const locks = await patchOf(LOCKFILES.map((name) => `:(glob)**/${name}`));
  return { base, paths, patch: source + locks };
}

/** The file sections of a `git diff` patch with the path each names (`diff --git a/<path> b/<path>`), in order. */
export function patchSections(patch: string): { path: string; text: string }[] {
  const parts = patch.split(/^(?=diff --git )/m).filter((part) => part !== "");
  return parts.map((text) => {
    const [head = ""] = text.split("\n", 1);
    const match = / b\/(.*)$/.exec(head);
    return { path: match?.[1] ?? "", text };
  });
}

/** The paths that differ between `base` and `tree`, in git's (byte-sorted) order. A rename lists both of its paths. */
export async function diffPaths(exec: Exec, root: string, base: string, tree: string): Promise<string[]> {
  return nulList(await git(exec, root, ["diff", "--no-renames", "--name-only", "-z", base, tree]));
}

/** The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included). */
export async function worktreeChangedPaths(exec: Exec, root: string, base: string): Promise<string[]> {
  return diffPaths(exec, root, base, await snapshotTree(exec, root));
}

/** A line `git diff --check` reports for a conflict marker it finds in an added line. */
const CONFLICT_MARKER_REPORT = /^(.+):\d+: leftover conflict marker$/;

/**
 * The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a
 * marker line and the file at `head` opens a conflict (`<<<<<<<`). A lone `=======` (a setext heading) is no conflict.
 */
export async function conflictMarkerFiles(exec: Exec, root: string, base: string, head: string): Promise<string[]> {
  const check = await exec(["git", "-c", "core.quotePath=false", "diff", "--check", "--no-color", base, head], { cwd: root, maxStdoutChars: GIT_STDOUT_MAX_CHARS });
  // Exit 2: the check found problems, whitespace ones included.
  const isCheckRun = check.exitCode === 0 || check.exitCode === 2;
  if (check.killed || !isCheckRun || check.stdoutTruncated) throw new Error(`git diff --check ${base} ${head}: ${outputTail(check.output)}`);
  const reported = check.stdout.split("\n").flatMap((line) => CONFLICT_MARKER_REPORT.exec(line)?.[1] ?? []);
  if (reported.length === 0) return [];
  const grep = await exec(["git", "--literal-pathspecs", "grep", "-l", "-z", "-E", "^<<<<<<<( |$)", head, "--", ...new Set(reported)], { cwd: root, maxStdoutChars: GIT_STDOUT_MAX_CHARS });
  // Exit 1: no file matched.
  if (grep.killed || (grep.exitCode !== 0 && grep.exitCode !== 1)) throw new Error(`git grep in ${head}: ${outputTail(grep.output)}`);
  return nulList(grep.stdout).map((match) => match.slice(`${head}:`.length)).sort();
}

/**
 * The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is,
 * so a rebase without conflict keeps it.
 */
export async function changeId(exec: Exec, root: string, base: string, tree: string): Promise<string> {
  const script = 'git diff --no-color --no-ext-diff --full-index "$1" "$2" | git patch-id --stable';
  const result = await exec(["sh", "-c", script, "sh", base, tree], { cwd: root, maxStdoutChars: PATCH_ID_CHARS });
  if (result.exitCode !== 0 || result.killed) throw new Error(`git patch-id: ${outputTail(result.output)}`);
  return result.stdout;
}

export interface FileCounts {
  path: string;
  /** Lines; 0 for a binary file. */
  added: number;
  removed: number;
}

/** Added and removed lines per changed path of `tree` against `base`, no renames. */
export async function diffFileCounts(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[]> {
  const fields = nulList(await git(exec, root, ["diff", "--no-renames", "--no-ext-diff", "--numstat", "-z", base, tree]));
  return fields.map((field) => {
    const [added = "", removed = "", ...path] = field.split("\t");
    return { path: path.join("\t"), added: Number(added) || 0, removed: Number(removed) || 0 };
  });
}

const MISSING_OBJECT_ERROR = /bad object|bad revision|unknown revision|not a valid object name/;

/** What `read` answers, or null when an object it names is no longer in the repository (gc, deleted branch). */
async function ifPresent<T>(read: Promise<T>): Promise<T | null> {
  try {
    return await read;
  } catch (error) {
    if (error instanceof Error && MISSING_OBJECT_ERROR.test(error.message)) return null;
    throw error;
  }
}

/** Whether the repository was deleted since it was recorded: git cannot even be spawned in it. */
const isRepositoryGone = (root: string): boolean => !existsSync(root);

/** `diffFileCounts`, or null when the repository, `base` or `tree` is gone. */
export async function diffFileCountsIfPresent(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[] | null> {
  if (isRepositoryGone(root)) return null;
  return ifPresent(diffFileCounts(exec, root, base, tree));
}

/** The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one git spawn. */
export async function commitTitlesIfPresent(exec: Exec, root: string, commits: readonly string[]): Promise<Map<string, { hash: string; title: string }>> {
  if (commits.length === 0 || isRepositoryGone(root)) return new Map();
  const output = await git(exec, root, ["log", "--no-walk", "--ignore-missing", "--format=%H%x00%h%x00%s", ...commits]);
  const lines = output.split("\n").filter((line) => line !== "");
  return new Map(lines.map((line) => {
    const [full = "", hash = "", title = ""] = line.split("\0");
    return [full, { hash, title }] as const;
  }));
}

/**
 * Deletes the package snapshots of the worktree `path` (btrfs subvolumes, `agent-subvol` when on PATH), for a caller
 * that removes the worktree next: one call each, where `git worktree remove` deletes every file of them.
 */
export async function dropPackageSnapshots(exec: Exec, path: string): Promise<void> {
  if (existsSync(path) && onPath("agent-subvol") !== null) await exec(["agent-subvol", "drop", path], { cwd: dirname(path) });
}

/**
 * Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)
 * and git's note of it. A path that does not exist is no error; throws when the folder or the note stays.
 * - Refuses a repository's main working tree (its `.git` is a directory): the folder would go with its repository
 */
export async function removeWorktree(exec: Exec, repo: string, path: string): Promise<void> {
  if (isMainWorkingTree(path)) throw new Error(`${path} is a repository's main working tree, not a linked worktree: it is not removed`);
  await dropPackageSnapshots(exec, path);
  // Also for a folder already gone: `prune` alone keeps a locked worktree's note.
  // Its failure is not final: a folder git does not know as a worktree is deleted below.
  await exec(["git", "worktree", "remove", "--force", "--force", path], { cwd: repo });
  await rm(path, { recursive: true, force: true });
  await git(exec, repo, ["worktree", "prune"]);
}

/** Whether `path` holds a repository of its own (`.git` a directory), where a linked worktree has a `.git` file. */
function isMainWorkingTree(path: string): boolean {
  return statSync(join(path, ".git"), { throwIfNoEntry: false })?.isDirectory() ?? false;
}

/** Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose. */
export function worktreePath(repo: string, name: string): string {
  return resolve(repo, "..", "worktrees", basename(repo), name);
}

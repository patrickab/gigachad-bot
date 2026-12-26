/**
 * Builds the commit a landing puts on the target from the gated head: a branch's merge commit or its one commit, with the
 * module map and changelog rendered into it. Consumes repo-map and the changelog of memory-store, provides both to `merge.ts`.
 * - A render adds only rendered pages and the changelog, so no gate runs again; one that fails leaves the landing without it
 * - A merge commit (`mergeLandingCommit`) holds the render itself: the branch and its commits stay as they are
 * - A conflict task's one commit names the commit it merges in as a further parent (`conflictLandingCommit`)
 * - One commit is replaced by one with the render folded in (`foldRender`), which the branch follows once that landed
 *   (`followRender`)
 */
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { withLandings, type Landing } from "memory-store/changelog";
import { isRenderedPath, renderMap, repoStoreName } from "memory-store/repo-map";
import { replaceHead } from "merge-queue";
import { CHANGELOG_FILE, changedTree, git, isAncestor } from "../base/git.ts";
import { timedOut, type Exec } from "../base/run.ts";
import { errorText, outputTail } from "../base/util.ts";
import { STACK_SUBJECT } from "./launch.ts";

/** A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. */
export type ChangelogEntry = Landing & { commit?: string };

/** How a branch lands as a merge commit. */
export interface MergeLanding {
  /** The landing commit's message, from the subjects of the branch's own commits (`ownSubjects`). */
  message: (subjects: string[]) => string;
  /** Set to the branch's last commit before the move, for a branch deleted after its landing; null: the branch stays. */
  ref: string | null;
  /** Earlier tips of the branch whose commits a conflict task replaced: they land in its history too. */
  replaced: string[];
}

/** The subjects of a branch's own commits: `onto..head` oldest first, without merges and stack commits of an earlier release. */
export async function ownSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]> {
  const log = await git(exec, root, ["log", "--reverse", "--no-merges", "--format=%s", `${onto}..${head}`]);
  return log.split("\n").filter((subject) => subject !== "" && !subject.startsWith(STACK_SUBJECT));
}

/** `head`, or a merge of its tree with the `replaced` tips it does not hold, so that git knows their commits as landed. */
async function withReplacedTips(exec: Exec, root: string, head: string, replaced: readonly string[]): Promise<string> {
  const missing: string[] = [];
  for (const tip of replaced) if (!(await isAncestor(exec, root, tip, head))) missing.push(tip);
  if (missing.length === 0) return head;
  const parents = [head, ...missing].flatMap((tip) => ["-p", tip]);
  return git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, ...parents, "-m", "factory: the commits a conflict task replaced"]);
}

/**
 * The commit a `merge-commit` landing of `merge.ts` puts on the target: `tree` (the gated `head`'s, rendered) with the
 * parents [`onto`, the branch's last commit], `onto` alone when that is the last commit too. Made also when no file
 * differs: whoever builds on the branch waits for a target that holds this commit. `onto` is the target's tip that `head` holds, never its tip of now: a
 * target that moved during the gates fails the move.
 */
export async function mergeLandingCommit(exec: Exec, root: string, { head, onto, tree }: { head: string; onto: string; tree: string }, landing: MergeLanding): Promise<string> {
  const lastCommit = await withReplacedTips(exec, root, head, landing.replaced);
  if (landing.ref !== null) await git(exec, root, ["update-ref", "-m", "factory: the branch's commits", landing.ref, lastCommit]);
  const message = landing.message(await ownSubjects(exec, root, onto, lastCommit));
  const parents = lastCommit === onto ? ["-p", onto] : ["-p", onto, "-p", lastCommit];
  return git(exec, root, ["commit-tree", "--no-gpg-sign", tree, ...parents, "-m", message]);
}

/**
 * `head`'s tree as one commit on `onto` with `mergesIn` as its further parent, so that git takes that commit for merged,
 * also when no file differs; `head` itself when `onto` holds it already.
 */
export async function conflictLandingCommit(exec: Exec, root: string, { head, onto }: { head: string; onto: string }, mergesIn: string, message: string): Promise<string> {
  if (await isAncestor(exec, root, mergesIn, onto)) return head;
  return git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, "-p", onto, "-p", mergesIn, "-m", message]);
}

const RENDERED_DIR = ".docs";

/** The tree of `commit` with its rendered paths replaced by `renderedFiles` (relative to `.docs`) under `worktree`. */
async function renderedTree(exec: Exec, root: string, commit: string, worktree: string, renderedFiles: string[]): Promise<string> {
  return changedTree(exec, root, commit, async (env) => {
    const committedPaths = (await git(exec, root, ["ls-files"], env)).split("\n").filter(isRenderedPath);
    const rendered = renderedFiles.map((file) => `${RENDERED_DIR}/${file}`);
    // Committed pages the render no longer writes are absent from the worktree, so `add -A` removes them.
    const pathspecs = [...new Set([...committedPaths, ...rendered])];
    if (pathspecs.length > 0) await git(exec, root, [`--work-tree=${worktree}`, "add", "-A", "-f", "--", ...pathspecs], env);
  });
}

/**
 * A commit of the rendered `tree` with the parents, author and message of `head` (the HEAD of `root`), not checked out.
 * Throws when the uncommitted changes of `root` are in the way of checking it out.
 */
export async function foldRender(exec: Exec, root: string, head: string, tree: string): Promise<string> {
  const fields = await git(exec, root, ["show", "-s", "--date=raw", "--format=%P%x00%an%x00%ae%x00%ad%x00%B", head]);
  const [parents, name, email, date, message] = fields.split("\0");
  const parentArgs = parents.split(" ").flatMap((parent) => ["-p", parent]);
  const author = { GIT_AUTHOR_NAME: name, GIT_AUTHOR_EMAIL: email, GIT_AUTHOR_DATE: date };
  const commit = await git(exec, root, ["commit-tree", "--no-gpg-sign", tree, ...parentArgs, "-m", message], author);
  await git(exec, root, ["read-tree", "--dry-run", "-m", "-u", head, commit]);
  return commit;
}

/** The tree of `commit` with its rendered module map brought up to date. */
async function mapTree(exec: Exec, root: string, commit: string): Promise<string> {
  const worktree = await mkdtemp(join(tmpdir(), "factory-render-"));
  try {
    const render = await renderMap(root, { store: await repoStoreName(root), commit, out: join(worktree, RENDERED_DIR) });
    return await renderedTree(exec, root, commit, worktree, render.files);
  } finally {
    await rm(worktree, { recursive: true, force: true });
  }
}

/** `tree` with `entries` added to its `CHANGELOG.md`; throws for a changelog the factory did not start. */
async function changelogTree(exec: Exec, root: string, tree: string, entries: readonly ChangelogEntry[]): Promise<string> {
  const isThere = (await git(exec, root, ["ls-tree", "--name-only", tree, "--", CHANGELOG_FILE])) !== "";
  const file = withLandings(isThere ? await git(exec, root, ["show", `${tree}:${CHANGELOG_FILE}`]) : null, entries);
  return changedTree(exec, root, tree, async (env, scratchDir) => {
    const path = join(scratchDir, CHANGELOG_FILE);
    await writeFile(path, file);
    const blob = await git(exec, root, ["hash-object", "-w", "--no-filters", path]);
    await git(exec, root, ["update-index", "--add", "--cacheinfo", `100644,${blob},${CHANGELOG_FILE}`], env);
  });
}

/** What a landing renders into its commit: the module map (`map`) and its changelog entries (none: the file stays). */
type LandingRender = { map: boolean; changelog: readonly ChangelogEntry[] };

/** The tree of `head` with its module map and changelog rendered. One that fails leaves the other: `failures` says why. */
export async function renderLanding(exec: Exec, root: string, head: string, render: LandingRender): Promise<{ tree: string; failures: string[] }> {
  const failures: string[] = [];
  const attempt = async (what: string, tree: string, renderTree: () => Promise<string>): Promise<string> => {
    try {
      return await renderTree();
    } catch (error) {
      failures.push(`rendering the ${what} failed: ${errorText(error)}`);
      return tree;
    }
  };
  let tree = await git(exec, root, ["rev-parse", `${head}^{tree}`]);
  if (render.map) tree = await attempt("module map", tree, () => mapTree(exec, root, head));
  if (render.changelog.length > 0) tree = await attempt("changelog", tree, () => changelogTree(exec, root, tree, render.changelog));
  return { tree, failures };
}

/** Checks the landed render of `head` out in `root`; the branch stays as it is, logged, when it moved off `head` meanwhile. */
export async function followRender(cleanup: Exec, root: string, head: string, rendered: string): Promise<void> {
  try {
    const replaced = await replaceHead({ exec: cleanup, cleanup, timedOut, cwd: root, from: head, to: rendered });
    if (replaced.kind === "refused") throw new Error(outputTail(replaced.output));
  } catch (error) {
    console.error(`merge: the branch of ${root} does not follow its landed render ${rendered}: ${errorText(error)}`);
  }
}

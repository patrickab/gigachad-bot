/**
 * Builds the commit a landing puts on the target from the gated head: the squash of a wave's commits, and the module
 * map and changelog rendered into it. Consumes repo-map and the changelog of memory-store, provides both to `merge.ts`.
 * - A render adds only rendered pages and the changelog, so no gate runs again; one that fails leaves the landing without it
 * - A kept branch gets the render as a child commit, so its pinned tip stays reachable; else it replaces the tip
 * - The branch follows its render only once that landed (`followRender`)
 */
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { withLandings, type Landing } from "memory-store/changelog";
import { isRenderedPath, renderMap, repoStoreName } from "memory-store/repo-map";
import { replaceHead } from "merge-queue";
import { CHANGELOG_FILE, changedTree, git } from "../base/git.ts";
import { timedOut, type Exec } from "../base/run.ts";
import { errorText, outputTail } from "../base/util.ts";
import { STACK_SUBJECT } from "./launch.ts";

/** A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. */
export type ChangelogEntry = Landing & { commit?: string };

export interface SquashLanding {
  ref: string;
  message: (subjects: string[]) => string;
  /** Earlier tips of the branch whose commits a conflict task replaced: the ref keeps them beside the head. */
  replaced: string[];
}

/** The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one). */
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]> {
  const log = await git(exec, root, ["log", "--reverse", "--no-merges", "--format=%s", `${onto}..${head}`]);
  return log.split("\n").filter((subject) => subject !== "" && !subject.startsWith(STACK_SUBJECT));
}

/**
 * The commit a squash lands for the gated `head` on `onto` (a `squashed-branch` landing of `merge.ts`): `ref` set to `head`, then
 * one commit of `head`'s tree on `onto`. `head` itself when it is one commit on `onto` or `onto` (then no ref is set).
 * Never on the target's tip of now: a target that moved during the gates fails the move.
 */
export async function squashCommit(exec: Exec, root: string, head: string, onto: string, squash: SquashLanding): Promise<string> {
  if (head === onto) return head;
  // A conflict task's one commit replaced the task commits: a merge of every tip keeps them all under the ref.
  const parents = [...squash.replaced, head].flatMap((tip) => ["-p", tip]);
  const kept = squash.replaced.length === 0 ? head : await git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, ...parents, "-m", `factory: the commits of ${squash.ref}`]);
  await git(exec, root, ["update-ref", "-m", "factory: the wave's commits", squash.ref, kept]);
  const subjects = await squashSubjects(exec, root, onto, kept);
  // A merge of the target into the branch is no single commit on `onto`: it is squashed too.
  const isOneCommitOnOnto = (await git(exec, root, ["rev-list", "--parents", "-n", "1", head])) === `${head} ${onto}`;
  if (kept === head && subjects.length === 1 && isOneCommitOnOnto) return head;
  const commit = await git(exec, root, ["commit-tree", "--no-gpg-sign", `${head}^{tree}`, "-p", onto, "-m", squash.message(subjects)]);
  const [landing, gated] = await Promise.all([git(exec, root, ["rev-parse", `${commit}^{tree}`]), git(exec, root, ["rev-parse", `${head}^{tree}`])]);
  if (landing !== gated) throw new Error(`the squash commit ${commit} has the tree ${landing}, not the gated ${gated}`);
  return commit;
}

const RENDERED_DIR = ".docs";
/** The message of a plan landing's render commit on top of its central tip. */
const RENDER_COMMIT_MESSAGE = "docs: render the module map and changelog";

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

/** A commit of `tree` with `head`'s parents, author and message. */
async function foldedCommit(exec: Exec, root: string, head: string, tree: string): Promise<string> {
  const fields = await git(exec, root, ["show", "-s", "--date=raw", "--format=%P%x00%an%x00%ae%x00%ad%x00%B", head]);
  const [parents, name, email, date, message] = fields.split("\0");
  const parentArgs = parents.split(" ").flatMap((parent) => ["-p", parent]);
  const author = { GIT_AUTHOR_NAME: name, GIT_AUTHOR_EMAIL: email, GIT_AUTHOR_DATE: date };
  return git(exec, root, ["commit-tree", "--no-gpg-sign", tree, ...parentArgs, "-m", message], author);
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

/**
 * Renders the module map and the changelog of `head` (the HEAD of `root`) into a commit, not checked out; `head` itself
 * when the render changes nothing. One that fails leaves the other: `failures` says why. Throws when the uncommitted
 * changes of `root` are in the way of checking the commit out.
 * - `keepCommits`: a child commit of `head`, since another repository may pin `head` itself
 * - else `head` folded: the rendered tree with `head`'s parents, author and message
 */
export async function renderInto(exec: Exec, root: string, head: string, render: LandingRender, keepCommits: boolean): Promise<{ commit: string; failures: string[] }> {
  const failures: string[] = [];
  const headTree = await git(exec, root, ["rev-parse", `${head}^{tree}`]);
  const attempt = async (what: string, tree: string, renderTree: () => Promise<string>): Promise<string> => {
    try {
      return await renderTree();
    } catch (error) {
      failures.push(`rendering the ${what} failed: ${errorText(error)}`);
      return tree;
    }
  };
  let tree = headTree;
  if (render.map) tree = await attempt("module map", tree, () => mapTree(exec, root, head));
  if (render.changelog.length > 0) tree = await attempt("changelog", tree, () => changelogTree(exec, root, tree, render.changelog));
  if (tree === headTree) return { commit: head, failures };
  const commit = keepCommits ? await git(exec, root, ["commit-tree", "--no-gpg-sign", tree, "-p", head, "-m", RENDER_COMMIT_MESSAGE]) : await foldedCommit(exec, root, head, tree);
  await git(exec, root, ["read-tree", "--dry-run", "-m", "-u", head, commit]);
  return { commit, failures };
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

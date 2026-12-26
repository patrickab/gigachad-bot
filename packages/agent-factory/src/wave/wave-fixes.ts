/**
 * The fix tasks the factory adds itself: a wave's conflict tasks and the reviewer's `fix:` tasks. The fix of a plan's
 * landing stop lives with the landing (`plan-landing.ts`).
 * - A plan's conflict with its target (`planConflict`) becomes the first task of a wave of its own (`plan-fix-waves.ts`),
 *   which starts and merges like any conflict task
 * - A wave's conflict, with its target or a source, met by a sync, its review or its merge, becomes one task. The central
 *   branch stays where it is meanwhile and never holds markers: other coders sync from it
 * - The task's branch starts on a commit with both sides between markers (`markersCommit`); its merge adds the conflicting
 *   commit as a further parent (`mergesIn` in `task/merge.ts`), so git takes it for merged and no later sync meets it again
 * - Only `factory.yaml` never holds markers: the central branch's version stands there whole, and the request says so
 * - Merged from all merge bases, as the sync does. A wave on a stack commit of an earlier release merges as its review
 *   does (`targetMergeBase`): a predecessor's changes in that commit are not the wave's
 * - A conflict in a protected file gets no task (`ProtectedConflictError`), it could never pass
 * - A `conflict` event without `from` is of an earlier release and ends as it began: the central branch moves onto the
 *   target's tip, and back when the task is cancelled
 */
import { loadTaskFiles, pathsMatching } from "../base/config.ts";
import { commitSubjects, CONFIG_PATH, git, holdsFile, isAncestor, mergeWithMarkers, stackInHistory, targetMergeBase } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { Tier } from "../answers.ts";
import type { CentralBranch, SyncConflict } from "../central-worktree/central.ts";
import type { LaunchInput } from "../task/launch.ts";
import { CONFLICT_TASKS } from "../task/state.ts";
import { FactoryError } from "../base/util.ts";
import type { NewWaveEvent, WaveConflict, WaveEvent, WaveFold, WaveTaskEntry } from "./wave-record.ts";
import { isOpenTask, validateTaskSpecs, waveTaskState, type TaskStates } from "./wave-tasks.ts";

/** A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand. */
export class ProtectedConflictError extends Error {
  constructor(message: string, readonly files: readonly string[]) {
    super(message);
  }
}

/** The central branch a conflict is met on and whose it is. */
type ConflictedBranch = Pick<CentralBranch, "repo" | "branch" | "target"> & { owner: "wave" | "plan" };

/** One side's `factory.yaml` of a conflict: the commit that holds it and whose it is, as a possessive ("the wave's"). */
type ConfigSide = { whose: string; commit: string };

/** What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where the others are. */
export async function configConflictText(repo: string, { kept, other, mergeBase }: { kept: ConfigSide; other: ConfigSide; mergeBase: string }): Promise<string> {
  const version = async (source: string) => ((await holdsFile(runCommand, repo, source, CONFIG_PATH)) ? `\`git show ${source}:${CONFIG_PATH}\`` : `none, ${source} holds no ${CONFIG_PATH}`);
  return [
    `${CONFIG_PATH} conflicts but holds no markers: your worktree holds ${kept.whose} version whole, as the factory works by it. Merge ${other.whose} change to it in yourself, no marker reminds you:`,
    `- ${kept.whose} version (your worktree's): ${await version(kept.commit)}`,
    `- ${other.whose} version: ${await version(other.commit)}`,
    `- the merge base's version: ${await version(mergeBase)}`,
  ].join("\n");
}

/**
 * The events that make a conflict work of the wave: a `conflict` event (the central branch's tip `head`, the commit
 * `onto` that did not merge, the conflicting files of their merge, else `files`) and the task `conflict-<n>` that
 * resolves it, its request naming the files and the subjects of both sides' commits.
 * - Null once the wave had `CONFLICT_TASKS` of its review and merge: the conflict blocks it. Those of syncs do not count
 * - Null for a sync's conflict that the wave's own merge does not meet: an earlier release's stack commit holds what a
 *   predecessor landed, which only that merge knows, or the branch moved since
 * - Throws `ProtectedConflictError` when a conflicting file is protected
 *
 * Parameters
 * ----------
 * conflict : SyncConflict | undefined
 *     SyncConflict -> what a sync met
 *     undefined -> the target's tip
 * label : string
 *     What the request calls the branch the commit is of.
 */
export async function conflictTask(fold: WaveFold, phase: WaveConflict["phase"], files: readonly string[], conflict?: SyncConflict, label = fold.target): Promise<{ key: string; events: NewWaveEvent[] } | null> {
  const isSync = phase === "sync";
  const capped = fold.conflicts.filter((earlier) => earlier.phase !== "sync");
  if (!isSync && capped.length >= CONFLICT_TASKS) return null;
  const { repo, branch, target } = fold;
  const head = await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);
  const onto = conflict?.commit ?? (await git(runCommand, repo, ["rev-parse", `refs/heads/${target}`]));
  const stackedBase = await stackedMergeBase(fold, head);
  const merge = await mergeWithMarkers(runCommand, repo, head, onto, stackedBase);
  if (isSync && merge.conflicts.length === 0) return null;
  const conflicted: ConflictedBranch = { repo, branch, target, owner: "wave" };
  await refuseProtected(conflicted, merge, label);
  const conflicting = merge.conflicts.length > 0 ? merge.conflicts : [...files];
  let n = fold.conflicts.length + 1;
  while (fold.tasks.some((task) => task.key === `conflict-${n}`)) n++;
  const key = `conflict-${n}`;
  const mergeBase = stackedBase ?? (await git(runCommand, repo, ["merge-base", head, onto]));
  const request = await conflictRequest(conflicted, { head, onto, mergeBase, files: conflicting, label });
  const spec: WaveTaskEntry = { key, title: `fix: resolve the conflict of ${fold.tag} with ${label}`, request, after: [], id: crypto.randomUUID() };
  const from = conflict?.from ?? { kind: "target" };
  return { key, events: [{ kind: "conflict", phase, key, head, onto, files: conflicting, from }, { kind: "tasks", tasks: [spec] }] };
}

/** A plan's conflict with its target as a wave is declared with it (`WaveInput.conflict`), and what its first task's coder reads. */
export type PlanConflict = { conflict: Omit<WaveConflict, "at" | "key">; request: string };

/**
 * The conflict of a plan's central branch, as it is now, with the commit `onto` of its target.
 * - Null when they do not conflict any more
 * - Throws `ProtectedConflictError` when a conflicting file is protected
 */
export async function planConflict({ repo, branch, target }: CentralBranch, { from, commit: onto }: SyncConflict): Promise<PlanConflict | null> {
  const head = await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);
  const merge = await mergeWithMarkers(runCommand, repo, head, onto);
  if (merge.conflicts.length === 0) return null;
  const conflicted: ConflictedBranch = { repo, branch, target, owner: "plan" };
  await refuseProtected(conflicted, merge, target);
  const files = merge.conflicts;
  const mergeBase = await git(runCommand, repo, ["merge-base", head, onto]);
  const request = await conflictRequest(conflicted, { head, onto, mergeBase, files, label: target });
  return { conflict: { phase: "sync", from, head, onto, files }, request };
}

/** The merge base for a wave on a stack commit of an earlier release (`targetMergeBase`); null: all that git finds. */
async function stackedMergeBase({ repo, target, base }: WaveFold, head: string): Promise<string | null> {
  const started = { mainBranch: target, baseSha: base };
  const isStacked = (await stackInHistory(runCommand, repo, started, head)) !== null;
  return isStacked ? targetMergeBase(runCommand, repo, started, head) : null;
}

/** Throws when a conflicting file is protected on the target or by the merged `factory.yaml`, which the task works by. */
async function refuseProtected({ repo, branch, target, owner }: ConflictedBranch, merge: { commit: string; conflicts: string[] }, label: string): Promise<void> {
  const rules = await Promise.all([merge.commit, `refs/heads/${target}`].map((commit) => loadTaskFiles(runCommand, repo, commit)));
  const untouchable = pathsMatching(merge.conflicts, rules.flatMap(({ config }) => config.protected));
  if (untouchable.length === 0) return;
  const byHand = `merge ${label} into ${branch} by hand${owner === "wave" ? ", then waves.retry" : ""}`;
  throw new ProtectedConflictError(`${label} conflicts with the ${owner} in ${untouchable.join(", ")}, protected, so no task may resolve it: ${byHand}`, untouchable);
}

type ConflictSides = { head: string; onto: string; mergeBase: string; files: readonly string[]; label: string };

/** What a conflict task's coder reads: which commit conflicts, what its worktree holds, both sides' commits. */
async function conflictRequest({ repo, branch, owner }: ConflictedBranch, { head, onto, mergeBase, files, label }: ConflictSides): Promise<string> {
  // A file one side deleted holds no markers: the merge keeps the other side's version.
  const marked: string[] = [];
  const deleted: string[] = [];
  for (const file of files) {
    if (file === CONFIG_PATH) continue;
    const [isInHead, isInOnto] = [await holdsFile(runCommand, repo, head, file), await holdsFile(runCommand, repo, onto, file)];
    if (isInHead === isInOnto) marked.push(`- ${file}`);
    else if (isInHead) deleted.push(`- ${file}: ${label} deleted it, the ${owner} changed it; your worktree holds the ${owner}'s version`);
    else deleted.push(`- ${file}: the ${owner} deleted it, ${label} changed it; your worktree holds ${label}'s version`);
  }
  const [ours, theirs] = [head.slice(0, 12), onto.slice(0, 12)];
  const isConfigConflicting = files.includes(CONFIG_PATH);
  const subjects = (base: string, tip: string) => commitSubjects(runCommand, repo, base, tip, files);
  const resolvedBy = owner === "wave" ? "your task" : "your task's wave";
  return [
    `Commit ${theirs} of ${label} conflicts with the ${owner}'s central branch ${branch}. Your task worktree is on the central branch's ${ours} with that commit merged in and the conflict markers committed. The central branch stays without them until ${resolvedBy} merges; its merge records ${theirs} as merged, so run no git merge or rebase of it yourself.`,
    ...(marked.length === 0 ? [] : [`These files hold both versions between conflict markers (<<<<<<< ${ours}… is the ${owner}, >>>>>>> ${theirs}… is ${label}):\n${marked.join("\n")}`]),
    ...(deleted.length === 0 ? [] : [`One side deleted these files, the other changed them (no markers): keep, delete or move what the change meant:\n${deleted.join("\n")}`]),
    ...(isConfigConflicting ? [await configConflictText(repo, { kept: { whose: `the ${owner}'s`, commit: head }, other: { whose: `${label}'s`, commit: onto }, mergeBase })] : []),
    `Commits of ${label} on them that the ${owner} lacks:\n${await subjects(head, onto)}`,
    `Commits of the ${owner} on them:\n${await subjects(onto, head)}`,
    "Resolve every conflict keeping what both sides meant, remove the markers, leave the rest of the merge as it is. If your worktree already holds the right result, change nothing and stop.",
  ].join("\n\n");
}

/** The conflict whose task is neither done nor cancelled; null: none. */
export function openConflict(fold: WaveFold, states: TaskStates): WaveConflict | null {
  const isOpen = ({ key }: WaveConflict) => fold.tasks.some((task) => task.key === key && isOpenTask(task, states));
  return fold.conflicts.find(isOpen) ?? null;
}

function isConflictCancelled(fold: WaveFold, { key }: WaveConflict, states: TaskStates): boolean {
  const task = fold.tasks.find((candidate) => candidate.key === key);
  return task !== undefined && waveTaskState(task, states) === "cancelled";
}

/**
 * Why a wave that is to be reviewed blocks instead: a conflict's task was cancelled and the central branch lacks its
 * commit. Null when none was, or when the wave blocked on a conflict since: `waves.retry` then tries it again.
 */
export async function cancelledConflictDetail(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[]): Promise<string | null> {
  const conflict = fold.conflicts.findLast((candidate) => isConflictCancelled(fold, candidate, states));
  if (conflict === undefined) return null;
  const hasBlockedSince = events.some((event) => event.kind === "stage" && event.stage === "blocked" && event.reason === "conflict" && event.at > conflict.at);
  if (hasBlockedSince || (await isAncestor(runCommand, fold.repo, conflict.onto, `refs/heads/${fold.branch}`))) return null;
  return `its conflict task ${conflict.key} was cancelled: its branch ${fold.branch} lacks ${conflict.onto.slice(0, 12)}; waves.retry tries the conflict again, or waves.cancel`;
}

/** Whether an earlier release recorded the conflict: its task lands on the central branch moved onto the target. */
const isOfEarlierRelease = (conflict: WaveConflict): boolean => conflict.from === undefined;

/** How the task of a conflict starts (`LaunchInput`); one of an earlier release moves the central branch first. */
export async function conflictStart(fold: WaveFold, conflict: WaveConflict): Promise<Pick<LaunchInput, "base" | "baseSha" | "mergesIn">> {
  if (!isOfEarlierRelease(conflict)) return { base: await markersCommit(fold, conflict), mergesIn: conflict.onto };
  await conflictBranch(fold, conflict);
  return { base: await markersCommit(fold, conflict), baseSha: conflict.onto };
}

/**
 * For a conflict of an earlier release: puts the wave's central branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing),
 * so its conflict task's commit lands on it. Any other tip, or the branch checked out somewhere: `failed`.
 */
async function conflictBranch(fold: WaveFold, conflict: WaveConflict): Promise<void> {
  const tip = await git(runCommand, fold.repo, ["rev-parse", `refs/heads/${fold.branch}`]);
  if (tip === conflict.onto) return;
  if (tip !== conflict.head) throw new FactoryError("failed", `its branch ${fold.branch} moved since the conflict of ${conflict.key} (${tip.slice(0, 12)}, not ${conflict.head.slice(0, 12)}): waves.cancel, or merge it by hand and waves.retry`);
  const worktrees = await git(runCommand, fold.repo, ["worktree", "list", "--porcelain"]);
  if (worktrees.split("\n").includes(`branch refs/heads/${fold.branch}`)) throw new FactoryError("failed", `its branch ${fold.branch} is checked out in a worktree: remove that worktree, then waves.retry`);
  await git(runCommand, fold.repo, ["update-ref", "-m", `factory: ${fold.branch} onto ${fold.target} for ${conflict.key}`, `refs/heads/${fold.branch}`, conflict.onto, conflict.head]);
}

/**
 * For a conflict of an earlier release: the latest conflict's task was cancelled or removed while the wave's central branch sits on the target's tip `conflictBranch`
 * moved it to: the central branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
 * sees an empty diff and records `merged` without the wave's change. Null when nothing is to undo, else whether the
 * branch is back (not while a worktree has it checked out) and the detail that says so.
 */
export async function restoreConflictBranch(fold: WaveFold, states: TaskStates): Promise<{ isBack: boolean; detail: string } | null> {
  const conflict = fold.conflicts.at(-1);
  if (conflict === undefined) return null;
  const isRemoved = !fold.tasks.some((task) => task.key === conflict.key);
  if (!isRemoved && !isConflictCancelled(fold, conflict, states)) return null;
  const tip = await git(runCommand, fold.repo, ["rev-parse", `refs/heads/${fold.branch}`]);
  if (tip !== conflict.onto) return null;
  const why = `its conflict task ${conflict.key} was cancelled`;
  const worktrees = await git(runCommand, fold.repo, ["worktree", "list", "--porcelain"]);
  if (worktrees.split("\n").includes(`branch refs/heads/${fold.branch}`)) {
    return { isBack: false, detail: `${why} and its branch ${fold.branch} is still on ${fold.target}'s ${conflict.onto.slice(0, 12)}, checked out in a worktree: remove that worktree, then waves.retry, which puts it back on ${conflict.head.slice(0, 12)}` };
  }
  await git(runCommand, fold.repo, ["update-ref", "-m", `factory: ${fold.branch} back from ${fold.target}, ${conflict.key} cancelled`, `refs/heads/${fold.branch}`, conflict.head, conflict.onto]);
  return { isBack: true, detail: `${why}: its branch ${fold.branch} is back on ${conflict.head.slice(0, 12)}; waves.retry brings the target in again, or waves.cancel` };
}

/** `restoreConflictBranch` for a wave that rests afterwards: the detail of its block, null when nothing was to undo. */
export async function undoConflictBranch(fold: WaveFold, states: TaskStates): Promise<string | null> {
  return (await restoreConflictBranch(fold, states))?.detail ?? null;
}

/**
 * The commit a conflict task's branch starts on: the central branch's `head` with the conflicting commit `onto` merged in
 * and the conflict markers left; for a conflict of an earlier release `onto` with `head` merged in. Its one parent is the
 * side merged into.
 */
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string> {
  const { head, onto } = conflict;
  const [ours, theirs] = isOfEarlierRelease(conflict) ? [onto, head] : [head, onto];
  return (await mergeWithMarkers(runCommand, fold.repo, ours, theirs, await stackedMergeBase(fold, head))).commit;
}

/** How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. */
export const REVIEWER_FIX_CAP = 3;

/**
 * The events of a fit pass's `fix:` task: a pending task `fix-<n>` titled `fix: ...` (a `tasks` event
 * `by: "reviewer"`); null once the wave has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.
 */
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null {
  const bare = fix.title.trim().replace(/^fix:\s*/i, "");
  const started = fold.fixes;
  if (started >= REVIEWER_FIX_CAP) return null;
  const keys = new Set(fold.tasks.map((task) => task.key));
  let n = started + 1;
  while (keys.has(`fix-${n}`)) n++;
  const key = `fix-${n}`;
  const tasks = validateTaskSpecs([{ key, title: `fix: ${bare}`, request: fix.request, model: fix.model ?? "small" }], fold.tasks);
  return { key, events: [{ kind: "tasks", tasks, by: "reviewer" }] };
}

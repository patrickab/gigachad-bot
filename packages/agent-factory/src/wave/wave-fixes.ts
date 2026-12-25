/**
 * The fix tasks the factory adds itself: a wave's conflict tasks and the reviewer's `fix:` tasks. The fix of a plan's
 * landing stop lives with the landing (`plan-landing.ts`).
 * - A wave's conflict is computed from the merge base its review and merge use (`targetMergeBase`): a predecessor's
 *   changes in its stack commit are not the wave's, also once the target was merged into the central branch
 * - A markers commit holds both sides of a conflict between markers; its fix task resolves them on a task branch started there.
 *   Only `factory.yaml` never holds markers: the target's version stands there whole, and the task's request says so
 * - A conflict task works by the target's protected paths and its diff holds the wave's whole change: a change that touches
 *   one gets no task (`ProtectedConflictError`), it could never pass
 */
import { CONFIG_PATH, loadTaskFiles, mergedTreeWithConfigOf, pathsMatching } from "../base/config.ts";
import { commitSubjects, diffPaths, git, holdsFile, mergeTrees, targetMergeBase, taskBase } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import type { Tier } from "../answers.ts";
import { CONFLICT_TASKS } from "../task/state.ts";
import { FactoryError } from "../base/util.ts";
import type { NewWaveEvent, WaveConflict, WaveFold, WaveTaskEntry } from "./wave-record.ts";
import { validateTaskSpecs, waveTaskState, type TaskStates } from "./wave-tasks.ts";

/** A wave's conflict no agent may resolve: its change touches files the target protects. The message says what to do by hand. */
export class ProtectedConflictError extends Error {}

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
 * The events that send a wave back to building when bringing its target in (`integrateTarget`) conflicted: a
 * `conflict` event (the central branch's tip `head`, the target's tip `onto`, the conflicting files of their merge, else
 * `rebaseFiles`) and the task `conflict-<n>` that resolves it, its request naming the files and the subjects of both
 * sides' commits. Null once the wave had `CONFLICT_TASKS`: the conflict blocks it. Throws `ProtectedConflictError` when
 * the wave's change touches a file the target's tip protects.
 */
export async function conflictTask(fold: WaveFold, phase: "review" | "merge", rebaseFiles: readonly string[]): Promise<{ key: string; events: NewWaveEvent[] } | null> {
  const count = fold.conflicts.length;
  if (count >= CONFLICT_TASKS) return null;
  const { repo, branch, target } = fold;
  const head = await git(runCommand, repo, ["rev-parse", `refs/heads/${branch}`]);
  const onto = await git(runCommand, repo, ["rev-parse", `refs/heads/${target}`]);
  const started = { mainBranch: target, baseSha: fold.base };
  const base = await taskBase(runCommand, repo, started, head);
  const mergeBase = await targetMergeBase(runCommand, repo, started, head);
  const merged = await mergeTrees(runCommand, repo, mergeBase, onto, head);
  // A protected file the wave deleted and the target changed is in the conflicts only: the merge keeps the target's version.
  const changed = new Set([...(await diffPaths(runCommand, repo, onto, merged.tree)), ...merged.conflicts]);
  const { config } = await loadTaskFiles(runCommand, repo, onto);
  const untouchable = pathsMatching([...changed], config.protected);
  if (untouchable.length > 0) {
    throw new ProtectedConflictError(`the wave's change touches ${untouchable.join(", ")}, protected on ${target}, so no task may resolve it: merge ${target} into ${branch} by hand, then waves.retry`);
  }
  const files = merged.conflicts.length > 0 ? merged.conflicts : [...rebaseFiles];
  const subjects = (tip: string) => commitSubjects(runCommand, repo, base, tip, files);
  let n = count + 1;
  while (fold.tasks.some((task) => task.key === `conflict-${n}`)) n++;
  const key = `conflict-${n}`;
  const isConfigConflicting = merged.conflicts.includes(CONFIG_PATH);
  // A file one side deleted holds no markers: the merge keeps the other side's version.
  const marked: string[] = [];
  const deleted: string[] = [];
  for (const file of files) {
    if (file === CONFIG_PATH && isConfigConflicting) continue;
    const [inOnto, inHead] = [await holdsFile(runCommand, repo, onto, file), await holdsFile(runCommand, repo, head, file)];
    if (inOnto && inHead) marked.push(`- ${file}`);
    else if (inHead) deleted.push(`- ${file}: ${target} deleted it, the wave changed it; your worktree holds the wave's version`);
    else if (inOnto) deleted.push(`- ${file}: the wave deleted it, ${target} changed it; your worktree holds ${target}'s version`);
    else marked.push(`- ${file}`);
  }
  const request = [
    `The wave's central branch ${branch} conflicts with ${target}. Your task worktree is on ${target}'s tip ${onto.slice(0, 12)} with the wave's whole change (${head.slice(0, 12)}) and its conflict markers committed on it as one commit.`,
    ...(marked.length === 0 ? [] : [`These files hold both versions between conflict markers (<<<<<<< ${onto.slice(0, 12)}… is ${target}, >>>>>>> ${head.slice(0, 12)}… is the wave):\n${marked.join("\n")}`]),
    ...(deleted.length === 0 ? [] : [`One side deleted these files, the other changed them (no markers): keep, delete or move what the change meant:\n${deleted.join("\n")}`]),
    ...(isConfigConflicting ? [await configConflictText(repo, { kept: { whose: `${target}'s`, commit: onto }, other: { whose: "the wave's", commit: head }, mergeBase })] : []),
    `Commits of ${target} on them since the wave branched off:\n${await subjects(onto)}`,
    `Commits of the wave on them:\n${await subjects(head)}`,
    "Resolve every conflict keeping what both sides meant, remove the markers, leave the rest of the wave's change as it is.",
  ].join("\n\n");
  const spec: WaveTaskEntry = { key, title: `fix: resolve the conflict of ${fold.tag} with ${target}`, request, after: [], id: crypto.randomUUID() };
  return { key, events: [{ kind: "conflict", phase, key, head, onto, files }, { kind: "tasks", tasks: [spec] }] };
}

/**
 * Puts the wave's central branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing),
 * so its conflict task's commit lands on it. Any other tip, or the branch checked out somewhere: `failed`.
 */
export async function conflictBranch(fold: WaveFold, conflict: WaveConflict): Promise<void> {
  const tip = await git(runCommand, fold.repo, ["rev-parse", `refs/heads/${fold.branch}`]);
  if (tip === conflict.onto) return;
  if (tip !== conflict.head) throw new FactoryError("failed", `its branch ${fold.branch} moved since the conflict of ${conflict.key} (${tip.slice(0, 12)}, not ${conflict.head.slice(0, 12)}): waves.cancel, or merge it by hand and waves.retry`);
  const worktrees = await git(runCommand, fold.repo, ["worktree", "list", "--porcelain"]);
  if (worktrees.split("\n").includes(`branch refs/heads/${fold.branch}`)) throw new FactoryError("failed", `its branch ${fold.branch} is checked out in a worktree: remove that worktree, then waves.retry`);
  await git(runCommand, fold.repo, ["update-ref", "-m", `factory: ${fold.branch} onto ${fold.target} for ${conflict.key}`, `refs/heads/${fold.branch}`, conflict.onto, conflict.head]);
}

/**
 * The latest conflict's task was cancelled or removed while the wave's central branch sits on the target's tip `conflictBranch`
 * moved it to: the central branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
 * sees an empty diff and records `merged` without the wave's change. Null when nothing is to undo, else whether the
 * branch is back (not while a worktree has it checked out) and the detail that says so.
 */
export async function restoreConflictBranch(fold: WaveFold, states: TaskStates): Promise<{ isBack: boolean; detail: string } | null> {
  const conflict = fold.conflicts.at(-1);
  if (conflict === undefined) return null;
  const task = fold.tasks.find((candidate) => candidate.key === conflict.key);
  if (task !== undefined && waveTaskState(task, states) !== "cancelled") return null;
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
 * The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the
 * conflict markers left (`factory.yaml` in conflict: `onto`'s version whole), one parent `onto`. Made in the repository, so no folder is needed.
 */
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string> {
  const base = await targetMergeBase(runCommand, fold.repo, { mainBranch: fold.target, baseSha: fold.base }, conflict.head);
  const merged = await mergeTrees(runCommand, fold.repo, base, conflict.onto, conflict.head);
  const subject = `chore: ${fold.tag}'s change on ${fold.target} with its conflict markers`;
  const tree = await mergedTreeWithConfigOf(runCommand, fold.repo, merged, conflict.onto);
  return git(runCommand, fold.repo, ["commit-tree", tree, "-p", conflict.onto, "-m", subject]);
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

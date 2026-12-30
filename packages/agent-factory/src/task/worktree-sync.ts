/**
 * Brings a running coder's worktree up to the tip of its mainBranch (contract target-sync, task side); the merge itself is
 * `syncWorktree` of `central-worktree/sync.ts`. A tip that conflicts with the coder's commits is not synced: the coder is told,
 * once per tip, to merge it itself; the task's merge and its conflict round remain the last resort.
 * - `boundarySync` is the sync at a coder's turn or run boundary, never while a tool runs, for both coder paths: the
 *   Pi task session (`pi/task-session.ts`) and a thread coder's step and run ends (`thread-task.ts`). Outside a wave the
 *   mainBranch is the repository's target and only a green tip (`targetGate`) merges. The coder is told only of a
 *   conflict (of its commits: not in a merge's conflict round, nor on a wave's conflict task), or, outside a wave, of an affected sync: a wave's orchestrator hears of the rest from the wave's sync record
 * - A task on a stack commit is not synced: its merge, which starts once the stack landed, brings the mainBranch in
 * - `worktreeRefusal`: the one check that a file-writing tool call stays inside the task worktree, for both paths. It
 *   reads the paths from the call's own input, so both judge the form the model wrote; `bash` is not judged
 */
import { existsSync, realpathSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { git, isAncestor, primaryCheckout, stackInHistory } from "../base/git.ts";
import { LANDED_HISTORY_MERGE, type Exec } from "../base/run.ts";
import { errorText, ifMissing, isRecord, writeAtomic } from "../base/util.ts";
import { affectedFiles, changedFiles, syncMessage, syncWorktree, targetGate, touchedFiles, type SyncRecords } from "../central-worktree/central.ts";
import type { Task } from "./state.ts";
import type { TaskRecord } from "./tasks.ts";

/** Custom type of the message that tells the coder of a sync of its worktree. */
export const SYNC_MESSAGE_TYPE = "factory-sync";

/** The message that carries `content`, what the coder must read of a sync. */
export const syncDraft = (content: string) => ({ type: "custom_message" as const, customType: SYNC_MESSAGE_TYPE, content, display: true });

type SyncedTask = Pick<Task, "branch" | "mainBranch" | "baseSha">;
type SyncedRecord = Pick<TaskRecord, "id" | "wave" | "repo" | "origin">;

/**
 * Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,
 * null when none. A failure is logged and leaves the coder's turn as it is.
 * `isMergeConflictRound`: the task's merge already told the coder of its conflict.
 */
export async function boundarySync(exec: Exec, cwd: string, task: SyncedTask, record: SyncedRecord | undefined, syncRecords: SyncRecords, isMergeConflictRound = false): Promise<string | null> {
  try {
    return await syncNotice(exec, cwd, task, record, syncRecords, isMergeConflictRound);
  } catch (error) {
    console.error(`factory: the sync of the worktree ${cwd} failed: ${errorText(error)}`);
    return null;
  }
}

async function syncNotice(exec: Exec, cwd: string, task: SyncedTask, record: SyncedRecord | undefined, syncRecords: SyncRecords, isMergeConflictRound: boolean): Promise<string | null> {
  // Its merge alone takes a task off its stack commit: until then a predecessor's landed commit would conflict with the
  // same change in the stack, and the task's diff would hold what else landed.
  if ((await stackInHistory(exec, cwd, task)) !== null) return null;
  // Outside a wave the mainBranch is the repository's target: no orchestrator decides, and only a green tip merges.
  const isLone = record?.wave == null;
  const tip = await git(exec, cwd, ["rev-parse", `refs/heads/${task.mainBranch}`]);
  if (isLone) {
    if (await isAncestor(exec, cwd, tip, "HEAD")) return null;
    const repo = record?.repo ?? (await primaryCheckout(exec, cwd)).primary;
    if ((await targetGate(repo, task.mainBranch, tip, record?.origin ?? null, process.env, syncRecords.landed)).state !== "green") return null;
  }
  const sync = await syncWorktree(exec, cwd, task, tip);
  if (sync === null) return null;
  if (!sync.isSynced) {
    // A wave's conflict task meets the conflict by its request.
    const isConflictTask = record?.wave != null && (await syncRecords.isWaveConflictTask(record.wave, record.id));
    if (isMergeConflictRound || isConflictTask) return null;
    if (!(await recordToldTip(exec, cwd, task.branch, tip))) return null;
    return headConflictMessage(task.mainBranch, tip, sync.conflicts);
  }
  if (sync.conflicts.length === 0 && !isLone) return null;
  const changed = await changedFiles(cwd, sync.from, sync.to);
  const files = await affectedFiles(cwd, null, changed, await touchedFiles(cwd, sync.to));
  if (sync.conflicts.length === 0 && files.length === 0) return null;
  return syncMessage({ cwd, ...sync, files }, syncRecords);
}

/**
 * Notes in the worktree's own git dir that the coder of `branch` is told of `tip`; false when it was already, also by
 * an earlier runner.
 */
async function recordToldTip(exec: Exec, cwd: string, branch: string, tip: string): Promise<boolean> {
  const path = resolve(cwd, await git(exec, cwd, ["rev-parse", "--git-path", "factory-told-conflict"]));
  const told = `${branch} ${tip}\n`;
  if ((await ifMissing(readFile(path, "utf8"), "")) === told) return false;
  await writeAtomic(path, told);
  return true;
}

function headConflictMessage(mainBranch: string, tip: string, files: readonly string[]): string {
  return [
    `Commit ${tip} of ${mainBranch} conflicts with your branch's commits, so it was not synced into your worktree. Conflicting files:`,
    ...files.map((file) => `- ${file}`),
    `Bring it in now: commit your uncommitted work, run \`${LANDED_HISTORY_MERGE} ${tip}\`, resolve each conflict keeping what both sides meant, \`git add\` the files and \`git commit --no-edit\`. Never commit a conflict marker. Then go on with your task.`,
  ].join("\n");
}

/** A `hashline_edit` input's file headers (`[PATH#TAG]`) and move targets (`MV PATH`); its body rows start with `+`. */
const HASHLINE_TARGETS = /^(?:\[(.+)#[0-9A-Fa-f]{4}\]|MV\s+(.+?))\s*$/gm;

/** The paths a call of a file-writing tool changes, as the call names them; none for any other tool. */
function writtenPaths(tool: string, input: unknown): string[] {
  if (!isRecord(input)) return [];
  if (tool === "write" || tool === "edit") return typeof input.path === "string" ? [input.path] : [];
  if (tool !== "hashline_edit" || typeof input.input !== "string") return [];
  return [...input.input.matchAll(HASHLINE_TARGETS)].map((match) => match[1] ?? match[2] ?? "");
}

/** `path` resolved from `cwd` as Pi's tools resolve it (`@`, `~`, `file://`), symlinks of its existing part followed. */
function realTarget(path: string, cwd: string): string {
  const unprefixed = path.replace(/^@/, "").replace(/^~(?=$|\/)/, homedir());
  const expanded = unprefixed.startsWith("file://") ? fileURLToPath(unprefixed) : unprefixed;
  const missingParts: string[] = [];
  let existing = resolve(cwd, expanded);
  while (!existsSync(existing)) {
    missingParts.unshift(basename(existing));
    existing = dirname(existing);
  }
  return join(realpathSync(existing), ...missingParts);
}

function isInside(root: string, path: string): boolean {
  const fromRoot = relative(root, path);
  return fromRoot !== ".." && !fromRoot.startsWith(`..${sep}`) && !isAbsolute(fromRoot);
}

/** Why the call of `tool` with `input` must not run: it writes outside the worktree `cwd`; null when it may. */
export function worktreeRefusal(tool: string, input: unknown, cwd: string): string | null {
  const worktree = realpathSync(cwd);
  const outside = writtenPaths(tool, input).filter((path) => !isInside(worktree, realTarget(path, cwd)));
  if (outside.length === 0) return null;
  return `${tool} refused: ${outside.join(", ")} lies outside your worktree ${worktree}. Write with paths relative to the worktree; a path into the repository's main checkout means the same relative path in the worktree`;
}

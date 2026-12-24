/**
 * The full run after a landing (contract `workspace-full-run`): `merge_gates` on the landed commit as a gate proof, and
 * one lone task that repairs the target when a gate fails.
 * - The land job's runner follows the proof to its end (`landWithFullRun`), holding the lock `fullRunLockPath`: a record
 *   still `running` without that lock reads as `error` (`workspaceView`)
 * - The record says `running` before the landing starts, so no reader sees `landed` without its run; the view shows it
 *   from `landed` on
 * - A proof of the commit another caller started meanwhile is followed instead of a second one (`sharedProof`). Its pass
 *   syncs what lands on the target; without `merge_gates` the landing itself does
 * - Never changes the landing: what breaks here ends as `error` in the record, a failed task start in the runner's log
 * - Fix tasks carry the tag `FIX_TASK_TAG`: one of the repository not done nor cancelled is unfinished, and a further
 *   failing run names it. The repository's lock makes the look and the start one step
 * - None for a target other than the default branch: its merge would push that branch, which a workspace's landing never does
 */
import { loadTaskFiles } from "../base/config.ts";
import { withLock } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { errorText, short } from "../base/util.ts";
import { lastFactoryState } from "../task/session-inbox.ts";
import { isFinal } from "../task/state.ts";
import { pokeDependents } from "../task/target-moved.ts";
import { listTasks, type TaskRecord } from "../task/tasks.ts";
import { proofRests, proofView, sharedProof, type ProofView } from "../wave/gates-prove.ts";
import { startLoneTask } from "../wave/wave-task-steps.ts";
import { findWorkspace, fixTaskLockPath, fullRunLockPath, isPublishedTarget, updateWorkspace, type FullRun, type WorkspaceRecord } from "./workspaces.ts";

type FixTask = NonNullable<FullRun["fixTask"]>;
type ProofFailure = NonNullable<ProofView["failing"]>;

export const FIX_TASK_TAG = "full-run";
const PROOF_POLL_MS = 1000;

/** Runs `land` for the `landing` workspace `id`, then the full run of what it landed, to its end. */
export async function landWithFullRun(id: string, land: () => Promise<void>, env: RunnerEnv): Promise<void> {
  await withLock(fullRunLockPath(id), `the full run of workspace ${short(id)} is busy`, 0, async () => {
    const proof = crypto.randomUUID();
    await recordFullRun(id, { proof, state: "running", failing: null, fixTask: null });
    try {
      await land();
    } finally {
      // Also after an error: a release that failed leaves the workspace landed.
      await followFullRun(await findWorkspace(id), proof, env);
    }
  });
}

async function recordFullRun(id: string, fullRun: FullRun | null): Promise<void> {
  await updateWorkspace(id, (record) => ({ ...record, fullRun }));
}

async function followFullRun(record: WorkspaceRecord, proof: string, env: RunnerEnv): Promise<void> {
  if (record.state !== "landed" || !record.lastLand?.ok) return;
  const end = await fullRun(record, record.lastLand.commit, proof, env).catch((error: unknown) => brokenRun(proof, errorText(error)));
  await recordFullRun(record.id, end);
}

const brokenRun = (proof: string, failing: string): FullRun => ({ proof, state: "error", failing, fixTask: null });

/** The ended full run of `commit`; null when the repository has no `merge_gates`. */
async function fullRun(record: WorkspaceRecord, commit: string, announced: string, env: RunnerEnv): Promise<FullRun | null> {
  const { repo, target } = record;
  const { config } = await loadTaskFiles(runCommand, repo, commit);
  if (config.merge_gates.length === 0) {
    await pokeDependents(repo, target, env);
    return null;
  }
  const proof = await sharedProof(repo, target, commit, null, null, env, announced);
  if (proof !== announced) await recordFullRun(record.id, { proof, state: "running", failing: null, fixTask: null });
  const { interrupted, failing } = await restedProof(proof);
  if (interrupted) return brokenRun(proof, "the proof's runner was interrupted");
  if (failing === null) return { proof, state: "passed", failing: null, fixTask: null };
  if (failing.cause === "environment") return brokenRun(proof, `${failing.step}: ${lastLine(failing.tail)}`);
  return { proof, state: "failed", failing: failing.step, fixTask: await fixTaskOf(record, commit, failing, env) };
}

async function restedProof(id: string): Promise<ProofView> {
  for (;;) {
    const view = await proofView(id);
    if (proofRests(view)) return view;
    await Bun.sleep(PROOF_POLL_MS);
  }
}

const lastLine = (text: string): string => text.trimEnd().split("\n").at(-1) ?? "";

/** The repository's unfinished fix task, else a new one; null when its start fails and for a target that is not published. */
async function fixTaskOf(record: WorkspaceRecord, commit: string, failing: ProofFailure, env: RunnerEnv): Promise<FixTask | null> {
  const { id, repo, target } = record;
  try {
    if (!(await isPublishedTarget(record))) return null;
    return await withLock(fixTaskLockPath(repo), `a fix task of ${repo} is starting`, Infinity, async () => {
      const task = (await unfinishedFixTask(repo)) ?? (await startFixTask(repo, target, commit, failing, env));
      return { id: task.id, title: task.title };
    });
  } catch (error) {
    console.error(`workspace ${short(id)}: the fix task of its full run did not start: ${errorText(error)}`);
    return null;
  }
}

async function unfinishedFixTask(repo: string): Promise<TaskRecord | null> {
  for (const task of await listTasks(repo)) {
    // A fix task is a lone one: a wave tagged alike passes its tag on to its tasks.
    if (task.tag !== FIX_TASK_TAG || task.wave !== null) continue;
    const last = await lastFactoryState(task.sessionDir, task.sessionId);
    if (last === undefined || !isFinal(last.state)) return task;
  }
  return null;
}

function startFixTask(repo: string, target: string, commit: string, failing: ProofFailure, env: RunnerEnv): Promise<FixTask> {
  const title = `fix: repair the full gates after ${short(commit)}`;
  return startLoneTask({ repo, title, request: fixRequest(commit, failing), overrides: {}, cwd: repo, target, tag: FIX_TASK_TAG, origin: null, env });
}

function fixRequest(commit: string, { step, tail, log }: ProofFailure): string {
  return [
    `The repository's full gates failed on commit ${commit}, which has landed on the branch you start from.`,
    `Failed command: \`${step}\``,
    `The end of its output (its \`rerun:\` lines, if any, are the commands that run only what failed):\n\n\`\`\`\n${tail}\n\`\`\``,
    `Full log: ${log}`,
    "Reproduce the failure on the current tip first. When it passes there, change nothing and say so. Otherwise repair only this failure, at its cause.",
  ].join("\n\n");
}

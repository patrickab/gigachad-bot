/**
 * Starting a wave's tasks (`startWaveTasks`), the wave runner's scheduler: which tasks may start is `wave-tasks.ts`'s,
 * this module launches them (`launchTask`) and records a `task` event for each.
 * - Only the wave's runner calls it, holding its lock: no task starts twice; an orphaned record is adopted
 * - Nothing starts before the wave's proof gate passed (`wave-proof-gate.ts`)
 * - While a conflict of the wave is open only its own task starts: others would work without the code it brings in
 * - Messages an older release queued on a pending task in the wave's log go into its coder's pool
 *   (`postQueuedMessages`). It goes with `older-coders.ts`, whose header says when
 */
import { join } from "node:path";
import { contractsForLaunch } from "./contracts.ts";
import { launchSpec } from "./wave-update.ts";
import { launchTask, type LaunchInput, type RunnerEnv, stackCommit } from "../task/launch.ts";
import { say } from "../agents/message-client.ts";
import { derivedMessageId } from "../agents/messages.ts";
import { runCommand } from "../base/run.ts";
import type { StoredSettings } from "../answers.ts";
import { tasksWithIds, type TaskRecord } from "../task/tasks.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { errorText, FactoryError, oneLine } from "../base/util.ts";
import { waveCoderSeat } from "./coder-seat.ts";
import { parseSenderLine } from "./older-coders.ts";
import { appendWaveEvent, readWave, waveDir } from "./wave-store.ts";
import { passedReview, stackOf, startableKeys, startsTasks } from "./wave-tasks.ts";
import { waveTaskViews } from "./wave-views.ts";
import { conflictStart, openConflict } from "./wave-fixes.ts";
import { proofGate } from "./wave-proof-gate.ts";

/**
 * The scheduler: starts every pending task of the wave whose stack (`stackOf`) has passed its review, through
 * `launchTask` with the wave's central branch as target; a stacked task on a `stackCommit` of its stack's reviewed changes
 * (skipped this step when they conflict: it stays pending, no `launch` event), the others on the central branch's tip; its tag, plan and id, and records a `task` event for each. Only the wave's runner calls
 * it, holding the runner's lock: no task starts twice. A pending task that has a record already (a runner
 * died between the launch and its `task` event) has it adopted instead of a second launch.
 * Nothing starts unless the wave is `building`. The launches run together; resolves with the started keys, or, once all
 * ended, throws (`refused` or `failed`) naming every key whose launch failed, the others recorded.
 * `signal` (the runner stops): every launch in flight is undone (`launchTask`), and it resolves with the keys started.
 * A conflict task (`conflictTask`) starts on the merge of its conflict with the markers left (`conflictStart`); the
 * wave's central branch stays, but for a conflict an earlier release recorded.
 */
export async function startWaveTasks(id: string, env?: RunnerEnv, signal?: AbortSignal): Promise<string[]> {
  const { declaration, fold } = await readWave(id);
  if (!startsTasks(fold.stage) || (await proofGate(fold)).state !== "passed") return [];
  const { states, views } = await waveTaskViews(fold);
  const rounds = new Map([...views].map(([key, view]) => [key, view.round]));
  // The wave's resolved models and roles: stored settings changed since never reach its tasks.
  const { models, roles, maxRounds } = declaration.overrides;
  const overrides: StoredSettings = { models, roles, maxRounds };
  const orphans = await tasksWithIds(fold.tasks.filter((task) => !task.started).map((task) => task.id));
  // Prepared one after another (an earlier release's conflict task's move of the central branch must not race a task worktree branching off it), then launched together.
  const launches: { key: string; launch: () => Promise<TaskRecord> }[] = [];
  const failures: { key: string; error: unknown }[] = [];
  const conflictAtWork = openConflict(fold, states);
  for (const key of startableKeys(fold, states, rounds)) {
    if (signal?.aborted) break;
    const found = fold.tasks.find((candidate) => candidate.key === key);
    if (found === undefined) continue;
    const orphan = orphans.get(found.id);
    if (orphan !== undefined) {
      // A runner that died after the launch: its record is adopted, no second launch.
      launches.push({ key, launch: async () => orphan });
      continue;
    }
    if (conflictAtWork !== null && key !== conflictAtWork.key) continue;
    const conflict = fold.conflicts.find((candidate) => candidate.key === key);
    const stack = stackOf(fold, key, states);
    let base: string | undefined;
    if (conflict === undefined && stack.length > 0) {
      // startableKeys vouches that every stacked task passed its review.
      const reviews = stack.map((stackedKey) => passedReview(fold, fold.tasks.find((task) => task.key === stackedKey)!, states, rounds)!);
      const stackTip = await stackCommit(runCommand, declaration.repo, fold.branch, reviews);
      // The reviewed changes conflict: a later step tries again, at the latest once the stack is merged.
      // Before `launchSpec`, whose `launch` event would lock the waiting task against `tasks.cancel` and `tasks.update`.
      if (stackTip === null) continue;
      base = stackTip;
    }
    // Launched with its spec as the log holds it now (`tasks.update` may have changed it since the fold above).
    const spec = await launchSpec(id, key, found.after);
    if (spec === null) continue;
    let start: Pick<LaunchInput, "base" | "baseSha" | "mergesIn"> = base === undefined ? {} : { base };
    try {
      if (conflict !== undefined) start = await conflictStart(fold, conflict);
    } catch (error) {
      failures.push({ key, error });
      continue;
    }
    const contractNames = fold.contracts ?? [];
    const contractRefs = "change" in spec ? spec.contracts : [];
    const hasContracts = contractNames.length > 0 || contractRefs.length > 0;
    const readContracts = async () => (hasContracts && declaration.plan ? await contractsForLaunch(declaration.plan, contractNames, contractRefs) : undefined);
    const sessionDir = join(waveDir(id), "sessions");
    launches.push({ key, launch: async () => launchTask({ repo: declaration.repo, title: spec.title, request: taskMarkdown(spec), overrides, target: fold.branch, tier: spec.model, role: spec.role, id: spec.id, tag: declaration.tag, plan: declaration.plan, wave: id, sessionDir, origin: declaration.origin, env, signal, ...start, contracts: await readContracts(), ...(spec.files === undefined ? {} : { files: spec.files }) }) });
  }
  const settled = await Promise.allSettled(
    launches.map(async ({ key, launch }) => {
      let record: TaskRecord;
      try {
        // Before the launch, so the coder gets them at its start and a crash after it loses none.
        await postQueuedMessages(id, key);
        record = await launch();
      } catch (error) {
        failures.push({ key, error });
        return [];
      }
      await appendWaveEvent(id, { kind: "task", key, taskId: record.id, sessionId: record.sessionId });
      try {
        // Until the `task` event an older release may have queued more; from it on it refuses to.
        const postedCount = await postQueuedMessages(id, key);
        if (postedCount > 0) await appendWaveEvent(id, { kind: "update", key, delivered: postedCount });
      } catch (error) {
        failures.push({ key, error });
      }
      return [key];
    }),
  );
  for (const result of settled) if (result.status === "rejected") throw result.reason;
  if (failures.length > 0 && !signal?.aborted) {
    const why = `starting its task ${failures.map(({ key }) => key).join(", ")} failed: ${[...new Set(failures.map(({ error }) => oneLine(errorText(error))))].join("; ")}`;
    throw new FactoryError(failures.every(({ error }) => error instanceof FactoryError && error.code === "refused") ? "refused" : "failed", why);
  }
  return settled.flatMap((result) => (result.status === "fulfilled" ? result.value : []));
}

/**
 * Posts the messages an older release queued on task `key` into its coder's pool, in order, and answers how many they
 * are. Repeated until they are marked delivered: their derived ids store each once.
 */
async function postQueuedMessages(waveId: string, key: string): Promise<number> {
  const { fold } = await readWave(waveId);
  const queued = fold.tasks.find((task) => task.key === key)?.messages ?? [];
  const { pool, partner, post } = waveCoderSeat(fold, key);
  for (const [index, line] of queued.entries()) {
    const { sender, text } = parseSenderLine(line);
    const author = sender === "supervisor" ? sender : undefined;
    await say({ pool, from: partner, to: post, text, author, id: derivedMessageId("queued-task-message", waveId, key, String(index)) });
  }
  return queued.length;
}

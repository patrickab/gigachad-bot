/**
 * The detached process that runs a task's agent for one message in a pi-slot, then releases the slot:
 * `bun runner.ts <taskId> <sessionDir> <sessionId> <inboxPath> <role> <message>`.
 * - Holds the slot's lease (`acquireSlot`, queued at the cap), appends the agent's record (`agent-runs.ts`) and runs the
 *   task flow on the agent's thread of the Pi engine (`thread-task.ts`). An unreachable engine fails the run
 * - Commits the task's work on its branch (`commitRestingWork`) before it releases the lease; when that fails, the slot
 *   keeps the task as its holder and its next lease tries again (`releaseWithUnsavedWork`). A checkout that is not
 *   ready then either (off the branch, mid rebase or merge) has its work kept under a ref (`saveDeadTaskWork`)
 * - Every run records its run facts (`recordLaunch`) before the agent starts: its system parts here, the role part and
 *   first message of a start with the start itself (`ops.ts`); wave and plan from the task record
 * - A wave's task links the wave's cross-repository dependencies into its slot (`waveSlotDependencies`)
 * - Imports node built-ins, flat `src/` modules and packages from the checkout's `node_modules`
 */
import { TASK_ROLES, type TaskRole } from "../answers.ts";
import { recordAgentLaunch, sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { contractCheck } from "../wave/contracts.ts";
import { compose, factParts } from "../agents/context-launcher.ts";
import { recordContext } from "../agents/agent-contexts.ts";
import { acquireSlot, type PiSlot } from "../pool/pi-slots.ts";
import { measureThreadAgent } from "../pool/agent-usage.ts";
import { isAssistantEnd, recordLaunch, type Assignment, type PiEvent, type SlotWait } from "../pool/launch-record.ts";
import { agentEngine } from "../base/engine.ts";
import { retitleTask, taskRunWave } from "../wave/wave-update.ts";
import { syncRecords } from "../plan/sync-facts.ts";
import { runThreadTask } from "./thread-task.ts";
import { lastSlotDir } from "../base/session-move.ts";
import { readTask } from "./tasks.ts";
import { rebuild, isResting, type StartPayload } from "./state.ts";
import { unlockFile } from "../base/lock.ts";
import { commitRestingWork, saveDeadTaskWork } from "./prepare-branch.ts";
import { runCommand } from "../base/run.ts";
import { cacheHitRate, errorText, FactoryError, piUsage } from "../base/util.ts";
import { lastFactoryState, readFactoryStates, TASK_SESSION_ENV } from "./session-inbox.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { pokeWave, readWave, waveSlotDependencies } from "../wave/wave-store.ts";
import { noteUndelivered } from "../wave/wave-update.ts";
import { TASK_ID_VALUE, TASK_WAVE_ENV } from "./launch.ts";

/** Commits the task's work in `worktree` on its branch, whatever state its agent left it in; false when that failed, which is logged. */
async function commitTaskWork(worktree: string, sessionDir: string, sessionId: string): Promise<boolean> {
  try {
    const task = rebuild(await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-task"))?.task;
    if (task === undefined) return true;
    const reason = await commitRestingWork(runCommand, worktree, task);
    if (reason !== null) console.error(`runner: the task's work stays uncommitted: ${reason}`);
    return reason === null;
  } catch (error) {
    console.error(`runner: committing the task's work: ${errorText(error)}`);
    return false;
  }
}

/** What a coder launch reads of a task. */
type TaskLaunch = Partial<Pick<StartPayload, "settings" | "agents">>;

/** The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's; undefined before either. */
export async function taskLaunch(sessionDir: string, sessionId: string, message: string): Promise<TaskLaunch | undefined> {
  const text = message.trimStart();
  if (text.startsWith(START_PREFIX)) return JSON.parse(text.slice(START_PREFIX.length)) as TaskLaunch;
  return rebuild(await sessionEntries(await sessionFile({ dir: sessionDir, id: sessionId }), "factory-task"))?.task;
}

const START_PREFIX = "/factory start ";

/** The follow-ups of the task's changed contracts (`contractCheck`), null when none; a failed look is logged and says none. */
async function contractNotes(taskId: string): Promise<string | null> {
  try {
    return await contractCheck(taskId);
  } catch (error) {
    console.error(`runner: looking at the task's contracts: ${errorText(error)}`);
    return null;
  }
}

/**
 * Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the
 * runner's exit code. The slot is freed only once the task's work is committed on its branch.
 */
export async function runTaskCommand(taskId: string, sessionDir: string, sessionId: string, inboxPath: string, role: TaskRole, command: string): Promise<number> {
  const record = await readTask(taskId);
  /** Ends the task's wait and interrupts its run. */
  const stopping = new AbortController();
  const stop = (signal: NodeJS.Signals) => {
    console.error(`runner: ${signal}, stopping the agent`);
    stopping.abort();
  };
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
  try {
    const prefer = (await lastSlotDir({ dir: sessionDir, id: sessionId })) ?? undefined;
    const askedAt = new Date().toISOString();
    const dependencies = record.wave === null ? undefined : waveSlotDependencies((await readWave(record.wave)).declaration);
    const lease = await acquireSlot({ repo: record.repo, checkout: { branch: record.branch }, dependencies, owner: { kind: "task", id: taskId }, prefer, stop: () => stopping.signal.aborted, saveDeadHolderWork: saveDeadTaskWork });
    if (lease === null) return 0;
    try {
      return await runInSlot(lease.slot, { askedAt, gotAt: new Date().toISOString() });
    } finally {
      const isWorkCommitted = await commitTaskWork(lease.slot.dir, sessionDir, sessionId);
      await (isWorkCommitted ? lease.release() : lease.releaseWithUnsavedWork());
    }
  } finally {
    process.off("SIGTERM", stop);
    process.off("SIGINT", stop);
  }

  /** The command's run on the task's thread in the slot, until the task rests after it left its rest. */
  async function runInSlot(slot: PiSlot, slotWait: SlotWait): Promise<number> {
    const startCount = (await readFactoryStates(sessionDir, sessionId)).count;
    /** Not a command: a message for the coder. */
    const plain = !command.trimStart().startsWith("/");
    // Before a coder turn this runner starts: a changed contract goes with its message (an answer included).
    const startNotes = plain ? await contractNotes(taskId) : null;
    const message = startNotes === null ? command : `${command}\n\n${startNotes}`;
    const launch = await taskLaunch(sessionDir, sessionId, message);
    const coder = launch?.agents?.coder;
    if (coder === undefined) throw new FactoryError("failed", `task ${taskId} has no recorded coder model: its start never ran`);
    const composed = await compose(role, { root: slot.dir, lane: launch?.settings?.lane });
    const contextSession = { dir: sessionDir, id: sessionId };
    // One launch per task session: only its start run records; the start appends the role section and first message.
    const isStartRun = startCount === 0;
    const assignment: Assignment = {
      role,
      agent: coder,
      systemPrompt: composed.system,
      session: contextSession,
      values: { [TASK_SESSION_ENV]: "1", [TASK_ID_VALUE]: taskId },
      message,
    };
    if (stopping.signal.aborted) return 0;
    const handle = `${role}:${taskId}`;
    const systemParts = composed.parts.filter((part) => part.stable);
    if (isStartRun) await recordContext(contextSession, { type: "launch", at: new Date().toISOString(), role, parts: systemParts });
    await recordAgentLaunch({ handle, role, caller: { kind: "task", id: taskId }, session: contextSession, at: new Date().toISOString() });
    const launchRecord = await recordLaunch({ agent: handle, role, wave: record.wave, plan: record.plan }, assignment, factParts(systemParts), slotWait);
    let firstAnswerRecord: Promise<void> | undefined;
    const observeLaunch = (event: PiEvent) => {
      launchRecord.observe(event);
      if (!isStartRun || firstAnswerRecord !== undefined || !isAssistantEnd(event)) return;
      const cacheShare = cacheHitRate(piUsage((event.message as { usage?: unknown }).usage));
      firstAnswerRecord = recordContext(contextSession, { type: "first_answer", cacheShare });
    };
    let engine: Awaited<ReturnType<typeof agentEngine>>;
    try {
      engine = await agentEngine((line) => console.error(`runner: ${line}`));
    } catch (error) {
      console.error(`runner: the agent did not start: ${errorText(error)}`);
      await launchRecord.exited();
      return 1;
    }
    const measurement = measureThreadAgent(sessionId, engine);
    const code = await runThreadTask(
      {
        engine,
        measurement,
        taskId,
        role,
        session: contextSession,
        slotDir: slot.dir,
        agent: coder,
        systemPrompt: composed.system,
        inboxPath,
        wave: () => taskRunWave(record),
        retitle: (title) => retitleTask(taskId, title),
        noteUndelivered: (waveId, text) => noteUndelivered(waveId, taskId, text),
        syncRecords,
        contractNotes: () => contractNotes(taskId),
        onEvent: (event) => {
          measurement.observe(event);
          observeLaunch(event);
        },
        signal: stopping.signal,
      },
      message,
    ).finally(() => measurement.end());
    await firstAnswerRecord;
    await launchRecord.exited();
    return code;
  }
}

/**
 * Pokes the task's wave (`FACTORY_TASK_WAVE`) when the task rests. A merged or cancelled wave is not poked: a runner
 * started for it does nothing, and the task runners `waves.cancel` stops would start one after it stopped the wave's.
 */
async function pokeTaskWave(sessionDir: string, sessionId: string): Promise<void> {
  const wave = process.env[TASK_WAVE_ENV];
  if (wave === undefined || wave === "") return;
  const state = await lastFactoryState(sessionDir, sessionId);
  if (state === undefined || !isResting(state.state)) return;
  if (waveFinal((await readWave(wave)).fold.stage)) return;
  await pokeWave(wave);
}

if (import.meta.main) {
  const [taskId, sessionDir, sessionId, inboxPath, role, message] = process.argv.slice(2);
  if (!taskId || !sessionDir || !sessionId || !inboxPath || !TASK_ROLES.includes(role as TaskRole) || message === undefined) {
    console.error(`usage: bun runner.ts <taskId> <sessionDir> <sessionId> <inboxPath> <${TASK_ROLES.join("|")}> <message>`);
    process.exit(2);
  }
  runTaskCommand(taskId, sessionDir, sessionId, inboxPath, role as TaskRole, message)
    .catch((error: unknown) => {
      console.error(`runner: ${errorText(error)}`);
      return 1;
    })
    .then(async (code) => {
      await pokeTaskWave(sessionDir, sessionId).catch((error: unknown) => console.error(`runner: poking the task's wave: ${errorText(error)}`));
      // The task lock handed to this runner, unless it names another holder by now.
      const lock = process.env.FACTORY_TASK_LOCK;
      if (lock) await unlockFile(lock).catch((error: unknown) => console.error(`runner: releasing the task lock: ${errorText(error)}`));
      process.exit(code);
    });
}

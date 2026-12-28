/**
 * The detached process that runs a task's agent for one message in a pi-slot, then releases the slot:
 * `bun runner.ts <taskId> <sessionDir> <sessionId> <inboxPath> <role> <message>`.
 * - Holds the slot's lease (`acquireSlot`, queued at the cap), appends the agent's record (`agent-runs.ts`) and runs the
 *   task flow on the agent's thread of the Pi engine (`thread-task.ts`). An unreachable engine fails the run
 * - Commits the task's work on its branch (`commitRestingWork`) before it releases the lease; when that fails, the slot
 *   keeps the task as its holder and its next lease tries again (`releaseWithUnsavedWork`). A checkout that is not
 *   ready then either (off the branch, mid rebase or merge) has its work kept under a ref (`saveDeadTaskWork`)
 * - A coder's longer wait for a known rate-limit reset gives the slot up too and leases one again after it
 *   (`waitWithoutSlot`); while anything stays uncommitted, a protected file too, it keeps the slot. The process lives on: it is the wait
 * - As it ends it completes a cancel asked for meanwhile (`completeRequestedCancel`), whose caller may have died
 * - Every run records its run facts (`recordThreadLaunch`) before the agent starts: its system parts here, the role part and
 *   first message of a start with the start itself (`ops.ts`); wave and plan from the task record
 * - A wave's task links the wave's cross-repository dependencies into its slot (`waveSlotDependencies`)
 * - Imports node built-ins, flat `src/` modules and packages from the checkout's `node_modules`
 */
import { TASK_ROLES, type TaskRole } from "../answers.ts";
import { sessionEntries, sessionFile } from "../agents/agent-runs.ts";
import { coderSeat } from "../wave/coder-seat.ts";
import { contractCheck } from "../wave/contracts.ts";
import { completeRequestedCancel } from "../wave/wave-task-steps.ts";
import { compose } from "../agents/context-launcher.ts";
import { recordThreadLaunch } from "../agents/thread-launch.ts";
import { acquireSlot, type PiSlot, type SlotLease } from "../pool/pi-slots.ts";
import { measureThreadAgent } from "../pool/agent-usage.ts";
import type { Assignment, SlotWait } from "../pool/launch-record.ts";
import { agentEngine } from "../base/engine.ts";
import { retitleTask, taskRunWave } from "../wave/wave-update.ts";
import { syncRecords } from "../plan/sync-facts.ts";
import { runThreadTask, type ThreadTaskInput } from "./thread-task.ts";
import { lastSlotDir, leaveSlot } from "../base/session-move.ts";
import { readTask } from "./tasks.ts";
import { rebuild, isResting, type StartPayload } from "./state.ts";
import { unlockFile } from "../base/lock.ts";
import { commitRestingWork, saveDeadTaskWork } from "./prepare-branch.ts";
import { git } from "../base/git.ts";
import { reportIgnoredKeysTo } from "../base/config.ts";
import { runCommand } from "../base/run.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { olderMessage } from "./tool-outbox.ts";
import { lastFactoryState, readFactoryStates } from "./session-inbox.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { pokeWave, readWave, waveSlotDependencies } from "../wave/wave-store.ts";
import { noteIgnoredKeys, noteUndelivered } from "../wave/wave-update.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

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
  const { wave } = record;
  if (wave !== null) reportIgnoredKeysTo((text) => noteIgnoredKeys(wave, text));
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
    const isStopped = () => stopping.signal.aborted;
    const leaseSlot = (preferredDir: string | undefined, stop: () => boolean) =>
      acquireSlot({ repo: record.repo, checkout: { branch: record.branch }, dependencies, owner: { kind: "task", id: taskId }, prefer: preferredDir, stop, saveDeadHolderWork: saveDeadTaskWork });
    /** Null while the coder waits without a slot. */
    let lease = await leaseSlot(prefer, isStopped);
    if (lease === null) return 0;
    /** The change of `lease` under way: a stop ends the task's run before a wait's own steps are done. */
    let leaseChange: Promise<void> = Promise.resolve();

    const giveUpSlot = async (held: SlotLease): Promise<void> => {
      const isWorkCommitted = await commitTaskWork(held.slot.dir, sessionDir, sessionId);
      if (!isWorkCommitted || (await git(runCommand, held.slot.dir, ["status", "--porcelain"])) !== "") return;
      await leaveSlot({ dir: sessionDir, id: sessionId });
      lease = null;
      await held.release();
    };
    const takeSlotAgain = async (preferredDir: string, stop: () => boolean): Promise<void> => {
      lease = await leaseSlot(preferredDir, stop);
    };
    const waitWithoutSlot: ThreadTaskInput["waitWithoutSlot"] = async (wait, isCancelled) => {
      const held = lease!;
      await (leaseChange = giveUpSlot(held));
      const isOver = await wait();
      if (!isOver || isStopped()) return null;
      const wasGivenUp = lease === null;
      if (wasGivenUp) await (leaseChange = takeSlotAgain(held.slot.dir, isCancelled));
      return lease === null ? null : { slotDir: lease.slot.dir, wasGivenUp };
    };

    try {
      return await runInSlot(lease.slot, { askedAt, gotAt: new Date().toISOString() }, waitWithoutSlot);
    } finally {
      // Its failure is the wait's to tell.
      await leaseChange.catch(() => undefined);
      await endLease(lease);
    }
  } finally {
    process.off("SIGTERM", stop);
    process.off("SIGINT", stop);
  }

  /** Frees the slot, its work committed or left to its next lease; null: the task holds none. */
  async function endLease(lease: SlotLease | null): Promise<void> {
    if (lease === null) return;
    const isWorkCommitted = await commitTaskWork(lease.slot.dir, sessionDir, sessionId);
    await (isWorkCommitted ? lease.release() : lease.releaseWithUnsavedWork());
  }

  /** The command's run on the task's thread in the slot, until the task rests after it left its rest. */
  async function runInSlot(slot: PiSlot, slotWait: SlotWait, waitWithoutSlot: ThreadTaskInput["waitWithoutSlot"]): Promise<number> {
    const startCount = (await readFactoryStates(sessionDir, sessionId)).count;
    /** Not a command: a message for the coder, not one with an older release's sender line, which goes through the pool. */
    const plain = !command.trimStart().startsWith("/") && olderMessage(command) === null;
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
      values: { [AGENT_VALUE.taskSession]: "1", [AGENT_VALUE.taskId]: taskId },
      message,
    };
    if (stopping.signal.aborted) return 0;
    const recordedLaunch = await recordThreadLaunch({
      handle: `${role}:${taskId}`,
      role,
      caller: { kind: "task", id: taskId },
      wave: record.wave,
      plan: record.plan,
      assignment,
      parts: composed.parts.filter((part) => part.stable),
      isContextRecorded: isStartRun,
      slotWait,
    });
    let engine: Awaited<ReturnType<typeof agentEngine>>;
    try {
      engine = await agentEngine((line) => console.error(`runner: ${line}`));
    } catch (error) {
      console.error(`runner: the agent did not start: ${errorText(error)}`);
      await recordedLaunch.exited();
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
        waitWithoutSlot,
        agent: coder,
        systemPrompt: composed.system,
        inboxPath,
        wave: () => taskRunWave(record),
        seat: () => coderSeat(record),
        retitle: (title) => retitleTask(taskId, title),
        noteUndelivered: (waveId, text) => noteUndelivered(waveId, taskId, text),
        syncRecords,
        contractNotes: () => contractNotes(taskId),
        onEvent: (event) => {
          measurement.observe(event);
          void recordedLaunch.observe(event);
        },
        signal: stopping.signal,
      },
      message,
    ).finally(() => measurement.end());
    await recordedLaunch.exited();
    return code;
  }
}

/**
 * Pokes the task's wave (`FACTORY_TASK_WAVE`) when the task rests. A merged or cancelled wave is not poked: a runner
 * started for it does nothing, and the task runners `waves.cancel` stops would start one after it stopped the wave's.
 */
async function pokeTaskWave(sessionDir: string, sessionId: string): Promise<void> {
  const wave = process.env[AGENT_VALUE.taskWave];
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
      await completeRequestedCancel(taskId).catch((error: unknown) => console.error(`runner: completing the task's cancel: ${errorText(error)}`));
      await pokeTaskWave(sessionDir, sessionId).catch((error: unknown) => console.error(`runner: poking the task's wave: ${errorText(error)}`));
      // The task lock handed to this runner, unless it names another holder by now.
      const lock = process.env[AGENT_VALUE.taskLock];
      if (lock) await unlockFile(lock).catch((error: unknown) => console.error(`runner: releasing the task lock: ${errorText(error)}`));
      process.exit(code);
    });
}

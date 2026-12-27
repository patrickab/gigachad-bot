/**
 * Starts a factory agent as an engine thread and records its launch, for every launch point: the read-only roles and
 * scouts (`role-child.ts`) and a task's coder (`task/runner.ts`, `task/thread-task.ts`). What a run does with its
 * thread stays with them.
 * - `recordThreadLaunch` writes all records of one launch, before the agent's first turn: the context record, the agent
 *   record (`agent-runs.ts`) and the run facts (`pool/launch-record.ts`); its first answer adds the cache share
 * - `startThread` starts a new thread from a role with its first turn. The thread record (`tool-server.ts`) is
 *   written as the tool grant is bound, before that turn; `recordSessionThread` adds the thread to the factory session's
 * - A thread's finding categories are resolved once, as it starts (`findingCategories` of `memory-store/report-finding`):
 *   from the default branch's `factory.yaml` and the role's row of `ROLES`. A later write of its record keeps them, so the agent is
 *   never refused a category it was shown. A name declared in both fails the start
 * - Every new thread is created `hidden`, which keeps it out of the owner's session lists
 * - An engine service too old for that rejects `outdated` until it is replaced, once it runs no turn: the start waits for
 *   it without a time limit. Listing the thread instead would show it to the owner, failing would lose the run
 * - Before a later run is sent to a thread, `endLeftRun` ends what a dead launcher left on it and `attachAsCreated`
 *   attaches its hooks
 * - The rerun after a rate limit: how often and after which wait; `rateLimitError` (`base/pi-events.ts`) recognises one
 */
import { EngineError, runRole, type Engine, type Role, type RoleRun, type RoleRunInput, type RunHooks, type SessionId } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { findingCategories, type FindingCategories } from "memory-store/report-finding";
import type { AgentLaunch } from "../answers.ts";
import { committedFindingCategories } from "../base/config.ts";
import { isAssistantEnd, type PiEvent } from "../base/pi-events.ts";
import { cacheHitRate, errorText, FactoryError, piUsage, writeAtomic } from "../base/util.ts";
import { recordLaunch, type Assignment, type SlotWait } from "../pool/launch-record.ts";
import { recordContext, type AgentSession, type ContextPartRecord } from "./agent-contexts.ts";
import { ROLES, type AgentRole, type RoleRow } from "./agent-roles.ts";
import { recordAgentLaunch, recordSessionThread, type AgentCaller } from "./agent-runs.ts";
import { factParts } from "./context-launcher.ts";
import { threadAgent, threadModel } from "./thread-agent.ts";
import { readThreadRecord, threadRecordPath, TOOL_SERVER_NAME, toolServerFor, type ThreadRecord } from "./tool-server.ts";

/** Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. */
export const RATE_LIMIT_RETRIES = 5;
const FIRST_RATE_LIMIT_WAIT_MS = 60_000;
const OUTDATED_ENGINE_RETRY_MS = 10_000;
const OUTDATED_ENGINE_WAIT =
  "the running engine service is an older version, which cannot start this agent. It is replaced once no session runs a turn; the agent then starts by itself";
/** How often a wait looks for a cancel. */
export const CANCEL_POLL_MS = 1000;

/** The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. */
export const rateLimitWaitMs = (retry: number): number => (Number(process.env.FACTORY_RATE_LIMIT_WAIT_MS) || FIRST_RATE_LIMIT_WAIT_MS) * 2 ** retry;

/** The wait before a start is tried again on an outdated engine service; `FACTORY_OUTDATED_ENGINE_RETRY_MS` sets it. */
const outdatedEngineRetryMs = (): number => Number(process.env.FACTORY_OUTDATED_ENGINE_RETRY_MS) || OUTDATED_ENGINE_RETRY_MS;

/** Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. */
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean> {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (cancelled()) return false;
    await Bun.sleep(Math.min(CANCEL_POLL_MS, end - Date.now()));
  }
  return !cancelled();
}

/** One launch as its records tell it. */
export interface ThreadLaunch {
  handle: string;
  role: AgentRole;
  caller: AgentCaller;
  wave: string | null;
  plan: string | null;
  assignment: Assignment;
  /** What the agent is told, as far as this launch composed it. */
  parts: readonly ContextPartRecord[];
  /** False for a launch that continues a context already recorded: no context record and no cache share. */
  isContextRecorded: boolean;
  slotWait: SlotWait | null;
}

/** A recorded launch: give it every event of the agent, then its exit. */
export interface RecordedLaunch {
  /** Resolves once the first answer's cache share is written; `exited` waits for it too. */
  observe(event: PiEvent): Promise<void>;
  exited(): Promise<void>;
}

/** Writes the records of `launch`; call it before the agent's first turn. */
export async function recordThreadLaunch(launch: ThreadLaunch): Promise<RecordedLaunch> {
  const { handle, role, caller, wave, plan, assignment, parts, isContextRecorded, slotWait } = launch;
  const { session } = assignment;
  const at = new Date().toISOString();
  if (isContextRecorded) await recordContext(session, { type: "launch", at, role, parts: [...parts] });
  await recordAgentLaunch({ handle, role, caller, session, at });
  const runFacts = await recordLaunch({ agent: handle, role, wave, plan }, assignment, factParts(parts), slotWait);
  let firstAnswerRecord: Promise<void> | undefined;
  return {
    observe(event) {
      runFacts.observe(event);
      const isFirstAnswer = firstAnswerRecord === undefined && isAssistantEnd(event);
      if (!isContextRecorded || !isFirstAnswer) return Promise.resolve();
      const { usage } = event.message as { usage?: unknown };
      firstAnswerRecord = recordContext(session, { type: "first_answer", cacheShare: cacheHitRate(piUsage(usage)) });
      return firstAnswerRecord;
    },
    async exited() {
      await firstAnswerRecord;
      await runFacts.exited();
    },
  };
}

/** What a new thread starts from. */
export interface ThreadStart {
  roleFile: Role;
  agentRole: AgentRole;
  agent: AgentLaunch;
  systemPrompt: string;
  /** The first turn's message. */
  message: string;
  title: string;
  /** The factory session the thread belongs to. */
  session: AgentSession;
  /** What the tool server knows the thread by; names its workspace. */
  record: ThreadRecord;
  hooks: RunHooks;
  onHandoffUsage?: RoleRunInput["onHandoffUsage"];
  /** Told once that the start waits for a newer engine service. */
  onEngineWait: (reason: string) => void;
  /** Ends that wait. */
  cancelled: () => boolean;
}

/**
 * Starts a new thread with its first turn and adds it to its session's, waiting while the engine service is too old for
 * it; null: cancelled during that wait.
 */
export async function startThread(engine: Engine, start: ThreadStart): Promise<RoleRun<unknown> | null> {
  const record: ThreadRecord = { ...start.record, findingCategories: await launchFindingCategories(start.record.workspace, start.agentRole) };
  let isWaitTold = false;
  while (true) {
    try {
      return await tryStartThread(engine, start, record);
    } catch (error) {
      const isEngineOutdated = error instanceof EngineError && error.code === "outdated";
      if (!isEngineOutdated) throw error;
    }
    if (!isWaitTold) start.onEngineWait(OUTDATED_ENGINE_WAIT);
    isWaitTold = true;
    if (!(await waitUnlessCancelled(outdatedEngineRetryMs(), start.cancelled))) return null;
  }
}

/** One try of `startThread`; a failed one leaves no tool grant behind. */
async function tryStartThread(engine: Engine, start: ThreadStart, record: ThreadRecord): Promise<RoleRun<unknown>> {
  const { roleFile } = start;
  const tools = await recordingToolServer({ role: roleFile.name, tools: roleFile.serverTools[TOOL_SERVER_NAME] ?? [] }, record);
  let run: RoleRun<unknown>;
  try {
    run = await runRole(engine, roleFile, {
      workspace: record.workspace,
      task: start.message,
      ...(await threadModel(engine, start.agent)),
      title: start.title,
      visibility: "hidden",
      toolServers: [tools.server],
      adaptAgent: await threadAgent(start.agentRole, start.systemPrompt),
      hooks: start.hooks,
      onHandoffUsage: start.onHandoffUsage,
    });
  } catch (error) {
    await tools.revokeUnsettled();
    throw error;
  }
  await recordSessionThread(start.session, run.session.id);
  return run;
}

/**
 * The tool server's `factory` server for one thread start, recording the new thread as its grant is bound, before
 * the first run. It issues `grant` whatever the places asked of it: the factory's tools are its own.
 * `revokeUnsettled`: after a failed start, revokes the grant unless it was bound or revoked: the machine-wide tool
 * server would keep it for the life of its process (runRole revokes its own failures).
 */
async function recordingToolServer(grant: { role: string; tools: readonly string[] }, record: ThreadRecord): Promise<{ server: ToolServer; revokeUnsettled(): Promise<void> }> {
  const server = await toolServerFor(grant);
  let issued: ToolGrant | undefined;
  let isSettled = false;
  const recording: ToolServer = {
    ...server,
    issue(): ToolGrant {
      const own = server.issue(grant);
      issued = own;
      const bind = async (thread: SessionId) => {
        isSettled = true;
        await writeThreadRecord(thread, record);
        await own.bind(thread);
      };
      const revoke = async () => {
        isSettled = true;
        await own.revoke();
      };
      return { ...own, bind, revoke };
    },
  };
  const revokeUnsettled = async () => {
    if (!isSettled) await (issued ?? server.issue(grant)).revoke();
  };
  return { server: recording, revokeUnsettled };
}

/** The finding categories of a factory agent of `role` working in the checkout `workspace`. */
export async function launchFindingCategories(workspace: string, role: AgentRole): Promise<FindingCategories> {
  const repository = await committedFindingCategories(workspace);
  const { findingCategories: additional }: RoleRow = ROLES[role];
  try {
    return findingCategories({ repository, additional, isFactoryAgent: true });
  } catch (error) {
    throw new FactoryError("invalid", errorText(error));
  }
}

/** Writes the thread's record; finding categories the thread already has stay when `record` names none. */
export async function writeThreadRecord(thread: SessionId, record: ThreadRecord): Promise<void> {
  const categories = record.findingCategories ?? (await readThreadRecord(thread))?.findingCategories;
  await writeAtomic(threadRecordPath(thread), JSON.stringify({ ...record, findingCategories: categories }));
}

/** Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts. */
export async function endLeftRun(engine: Engine, thread: SessionId): Promise<string[]> {
  const unsent = await takeBackPending(engine, thread);
  await engine.interrupt(thread);
  return unsent;
}

/** Takes the thread's pending messages back, so none of them starts a turn; answers their texts. */
export async function takeBackPending(engine: Engine, thread: SessionId): Promise<string[]> {
  const texts: string[] = [];
  for (const { id } of await engine.pendingMessages(thread)) {
    try {
      const content = await engine.takeBackPending(thread, id);
      texts.push(...content.flatMap((part) => (part.type === "text" ? [part.text] : [])));
    } catch (error) {
      // The running turn took the message meanwhile.
      const isNoLongerPending = error instanceof EngineError && (error.code === "not_found" || error.code === "conflict");
      if (!isNoLongerPending) throw error;
    }
  }
  return texts;
}

/** Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good. */
export async function attachAsCreated(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void> {
  try {
    await engine.attachHooks(thread, hooks);
  } catch (error) {
    if (!(error instanceof EngineError && error.code === "invalid_input")) throw error;
    const { afterStep: _afterStep, ...runHooks } = hooks;
    await engine.attachHooks(thread, runHooks);
  }
}

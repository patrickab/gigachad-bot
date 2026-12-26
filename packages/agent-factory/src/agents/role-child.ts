/**
 * The run of every read-only role child (reviewer, orchestrator, architect, scout, committer): an agent that reads its folder,
 * never changes it. A run is its events, how it ended and its typed handoff.
 * - A run is a thread of the role's file (`roles/<role>.role.md`, `runRole`) in a reading folder (`withRoleSlot`), bare
 *   and at a detached checkout, never in a pi-slot. A folder it changed is put back and the run reports what it changed
 *   (`edited`); the request's `dependencies` are the folder's `.deps` links
 * - A run whose engine cannot be reached ends `failed` with that reason before anything of it is recorded
 * - A run the provider's error ended is `failed` with it (`threadEnd`); on a rate limit it runs again after a wait
 *   (`runRoleChild`)
 * - Every run appends its agent record (`agent-runs.ts`) before it starts, a rerun included
 * - Its system prompt is a file in its session dir, written when its session starts: a resumed session keeps it
 * - A session's cwd is its folder (`session-move.ts`), pointed at the slot it runs in: a resume in another slot keeps
 *   its prompt cache
 * - Every run records its run facts (`recordLaunch`): its `facts` when given (the scout runner), else wave from a wave
 *   caller and plan from the role's plan value; the wait for the folder, with the reading folders in use and their cap,
 *   goes with the first run in a lease only (`slotWaits`, keyed by the leased slot object)
 * A run's thread:
 * - Workspace: the session's folder when it points at the slot, else the slot folder; never the resolved path
 * - First run of a session: `runRole` on the tier's harness and model (`threadModel`) with the prompt alone, the role file's
 *   server tools and definition the factory's (`thread-agent.ts`); `recordSessionThread` (`agent-runs.ts`) adds the engine's
 *   session to the factory session's threads. A later run (a rate-limit rerun, the orchestrator's next turns) sends
 *   its prompt to the last thread, never resolved again; a deleted thread starts a new one
 * - Its one run hook ranges an unranged `read` (`rangedReadDecision`). It is fixed when the thread is created and
 *   attached again before a later run is sent; a thread of an earlier release was created without it and runs on so.
 *   `RoleLaunch.afterStep` is attached the same way
 * - A later run first ends what a dead launcher left on the thread: pending messages are taken back and a running turn
 *   is interrupted
 * - A handoff `RoleLaunch.takeHandoff` refuses goes back to the thread as the next turn, at most
 *   `MAX_HANDOFF_CORRECTIONS` times; the run then ends with the last refusal (`RoleRun.refusal`)
 * - No place file applies, the user's or the repository's: they are for the user's threads. The `factory` tool grant
 *   is `ROLES`' (`loadThreadRole`, `recordingToolServer`). A `RoleError` ends the run `failed`, naming the file and its issues
 * - The turn's output schema is `RoleLaunch.outputSchema`, which role files do not hold. A turn that ends without a valid
 *   answer is asked for it outside the conversation (`awaitHandoff`), its cost kept with the session (`recordAskedUsage`)
 * - Its thread record (`tool-server.ts`) is written before each run: in the grant's bind on a new thread. It names the
 *   release that launched the run
 * - Every new thread is named in `<factoryHome>/agent-threads` as it is created (`recordingEngine`), one id per line,
 *   never removed: gigachad's backend reads it to keep factory agents out of the owner's sessions. Not in the grant's
 *   bind: a role without a factory tool (committer) gets no grant
 * - Its launch is measured from the engine's figures of the thread (`measureThreadAgent`), until the run ends
 * - Events reach `onEvent` while the turn goes on, in Pi's shapes (`ThreadFollower`, `thread-transcript.ts`);
 *   nothing is written to a session file: views and cost readers read the thread (`agentSessionEntries`); a cancel
 *   interrupts the turn at once
 * - Scout, reviewer, architect and committer calls (`ONE_RUN_ROLES`) each start a new thread, resumed only by their own rate-limit
 *   reruns, and revoke it after: a reviewer's context never holds an earlier review's diff. The session keeps every
 *   thread listed, so each run stays readable
 */
import { access, appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { Schema } from "harness-bridge/schema";
import { awaitHandoff, EngineError, RoleError, runRole, type Engine, type Json, type Awaitable, type JsonSchema, type Role, type RunHooks, type SessionId, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { agentEngine } from "../base/engine.ts";
import { revokeThread, threadRecordPath, TOOL_SERVER_NAME, toolServerFor, type ThreadRecord } from "./tool-server.ts";
import { git, nulList, snapshotTree } from "../base/git.ts";
import { compose, type ContextInput } from "./context-launcher.ts";
import { loadThreadRole, rangedReadDecision, threadAgent, threadModel } from "./thread-agent.ts";
import { contextPart, recordContext, type ContextPartRecord } from "./agent-contexts.ts";
import { isAssistantEnd, RATE_LIMIT_PATTERN, recordLaunch, type Assignment, type LaunchRecord, type PiEvent, type RunEnd, type SlotWait } from "../pool/launch-record.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { measureThreadAgent } from "../pool/agent-usage.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import type { SlotDependencies } from "../pool/pi-slots-folder.ts";
import { AGENT_ROLE_ENV, ROLES, type AgentRole, type RoleRow } from "./agent-roles.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { factParts } from "./context-launcher.ts";
import { recordAgentLaunch, recordSessionThread, sessionFile, sessionThread, type AgentCaller } from "./agent-runs.ts";
import { recordAskedUsage, ThreadFollower, transcriptItems } from "./thread-transcript.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { runCommand } from "../base/run.ts";
import { lastSlotDir, moveSession, sessionFolder } from "../base/session-move.ts";
import { factoryHome } from "../base/home.ts";
import type { AgentLaunch } from "../answers.ts";
import { cacheHitRate, FactoryError, piUsage, writeAtomic } from "../base/util.ts";

/** Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. */
export const RATE_LIMIT_RETRIES = 5;
const FIRST_RATE_LIMIT_WAIT_MS = 60_000;
const CANCEL_POLL_MS = 1000;

/** The wait for each leased reading folder, taken by the first run in it: `withRoleSlot`'s callers hand the slot on, not the wait. */
const slotWaits = new WeakMap<PiSlot, SlotWait>();

/** The role child's system prompt in its session dir: written when its session starts, the assignment's `systemPrompt`. */
const SYSTEM_PROMPT_FILE = "system-prompt.md";

const RANGED_READ_HOOKS: RunHooks = { beforeTool: { alsoTools: ["read"], decide: rangedReadDecision } };

/** How often a refused handoff goes back to its thread. */
const MAX_HANDOFF_CORRECTIONS = 2;

type ReadOnlyRole = "reviewer" | "orchestrator" | "architect" | "scout" | "committer";

/** Roles whose thread serves one run: revoked when it ends. The others keep theirs for their wave. */
const ONE_RUN_ROLES: ReadonlySet<ReadOnlyRole> = new Set(["scout", "reviewer", "architect", "committer"]);

/** A read-only role child in a reading folder it may read, not change. */
export interface RoleLaunch {
  /** Its reading folder, at a detached checkout; compared before and after the run. The pi's cwd is the session's folder pointed at it. */
  slot: PiSlot;
  /** The session directory; holds the system prompt file. */
  dir: string;
  /** Continue (or create) this session. */
  sessionId: string;
  /** The role whose tools and settings the child gets. */
  agentRole: AgentRole;
  /** Its agent record's handle and caller (contract agent-records). */
  handle: string;
  caller: AgentCaller;
  /** Its tier, model and thinking level. */
  agent: AgentLaunch;
  /** The repository's own prompt for the role, after the factory's. */
  rolePrompt: string | undefined;
  /** The map part of the system prompt (`goalMap`'s index), used when its file is written; absent: no map. */
  systemMap?: Partial<Record<ContextInput, string>>;
  prompt: string;
  /** The volatile parts composed for this run: of the prompt itself or of the brief it points to; absent: a plain prompt. */
  promptParts?: readonly ContextPartRecord[];
  /** The agent values its tools read. */
  values?: Record<string, string>;
  /** The wave and plan its run facts carry; absent: a wave caller's wave and the plan its role's plan value names. */
  facts?: { wave: string | null; plan: string | null };
  /** The wave's or the task's log. */
  log: (text: string) => void;
  /** Aborts the run, or ends a rate-limit wait early. */
  cancelled: () => boolean;
  onEvent?: (event: PiEvent) => void | Promise<void>;
  /** The answer format of a turn; absent: it answers in text. */
  outputSchema?: Schema<unknown> | JsonSchema;
  /** Takes a turn's handoff; refuses it by throwing a `FactoryError` whose text the thread is told. */
  takeHandoff?: (handoff: Json) => Awaitable<void>;
  /** A thread's step hook (`RunHooks.afterStep`). */
  afterStep?: RunHooks["afterStep"];
}

/** The provider error the run's last assistant message ended on, null when it ended on none. */
function providerError(events: readonly PiEvent[]): string | null {
  const last = events.findLast(isAssistantEnd)?.message as { stopReason?: string; errorMessage?: unknown } | undefined;
  if (last?.stopReason !== "error") return null;
  return typeof last.errorMessage === "string" ? last.errorMessage : "the provider ended the answer on an error without a message";
}

/** The provider's rate-limit error that ended the child's run, null when its run did not end on one. */
export function rateLimitError(events: readonly PiEvent[]): string | null {
  const error = providerError(events);
  return error !== null && RATE_LIMIT_PATTERN.test(error) ? error : null;
}

/** The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. */
export const rateLimitWaitMs = (retry: number): number => (Number(process.env.FACTORY_RATE_LIMIT_WAIT_MS) || FIRST_RATE_LIMIT_WAIT_MS) * 2 ** retry;

/** Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. */
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean> {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (cancelled()) return false;
    await Bun.sleep(Math.min(CANCEL_POLL_MS, end - Date.now()));
  }
  return !cancelled();
}

/**
 * A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
 * `isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
 * `handoff`: a turn's output, valid against its schema; null for a turn that ended without one.
 * `refusal`: why `takeHandoff` refused the last handoff and no later one was taken.
 */
export interface RoleRun {
  events: PiEvent[];
  end: RunEnd;
  durationMs: number;
  edited: string[];
  isSystemPromptWritten: boolean;
  handoff: Json | null;
  refusal?: string;
}

type RunOutcome = { events: PiEvent[]; end: RunEnd; handoff: Json | null; refusal?: string };

export interface RoleSlotRequest {
  repo: string;
  /** What its folder holds, detached. */
  commit: string;
  /** The `.deps` links of the folder; absent: none. */
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  /** An agent its waiting parent started: never queues for the cap. */
  child: boolean;
  /** The session the launch continues: its last folder is preferred, its session folder pointed at the leased one before `run`. */
  session?: { dir: string; id: string };
  cancelled: () => boolean;
}

/** The reading folders in use, the caller's own included, and their cap. */
async function readingFoldersInUse(): Promise<SlotWait["folders"]> {
  const { cap, slots } = await lookReadingFolders();
  return { inUse: slots.filter(({ owner }) => owner !== null).length, cap };
}

/**
 * Runs `run` in a reading folder leased for it, released whatever `run` does; null when cancelled while queued.
 * `run` gets the folder its prompts name and read: the request's session folder, else the leased one.
 */
export async function withRoleSlot<T>(request: RoleSlotRequest, run: (slot: PiSlot, folder: string) => Promise<T>): Promise<T | null> {
  const { session } = request;
  const prefer = session === undefined ? undefined : ((await lastSlotDir(session)) ?? undefined);
  const askedAt = new Date().toISOString();
  const lease = await acquireReadingFolder({ repo: request.repo, commit: request.commit, dependencies: request.dependencies, owner: request.owner, prefer, child: request.child, stop: request.cancelled });
  if (lease === null) return null;
  const gotAt = new Date().toISOString();
  try {
    slotWaits.set(lease.slot, { askedAt, gotAt, folders: await readingFoldersInUse() });
    if (session === undefined) return await run(lease.slot, lease.slot.dir);
    await moveSession(session, await sessionFile(session), lease.slot.dir);
    return await run(lease.slot, sessionFolder(session));
  } finally {
    await lease.release();
  }
}

/**
 * A read-only role child in its reading folder. No time limit: only a cancel (an abort) ends it early.
 * - A run that ends on a rate limit runs again in the same session and slot after a growing wait; after
 *   `RATE_LIMIT_RETRIES` the last run is answered as it is
 * - Null: cancelled between runs
 */
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null> {
  let engine: Engine;
  try {
    engine = await agentEngine(input.log);
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    input.log(`the ${role} did not start: ${error.message}`);
    return { events: [], end: { kind: "failed", error: error.message }, durationMs: 0, edited: [], isSystemPromptWritten: false, handoff: null };
  }
  // A one-run role never resumes the thread of an earlier call: only one this call starts.
  const earlierThread = ONE_RUN_ROLES.has(role) ? await sessionThread({ dir: input.dir, id: input.sessionId }) : null;
  try {
    return await runWithRetries(role, input, engine, earlierThread);
  } finally {
    if (ONE_RUN_ROLES.has(role)) await revokeOwnThread(input, earlierThread);
  }
}

async function runWithRetries(role: ReadOnlyRole, input: RoleLaunch, engine: Engine, earlierThread: SessionId | null): Promise<RoleRun | null> {
  let isSystemPromptWritten = false;
  for (let retry = 0; ; retry++) {
    const run = await runRoleChildOnce(role, input, engine, earlierThread);
    isSystemPromptWritten ||= run.isSystemPromptWritten;
    const error = rateLimitError(run.events);
    if (error === null || retry === RATE_LIMIT_RETRIES) return { ...run, isSystemPromptWritten };
    const waitMs = rateLimitWaitMs(retry);
    input.log(`the ${role} hit a rate limit (${error}): retry ${retry + 1} of ${RATE_LIMIT_RETRIES} in ${Math.round(waitMs / 1000)}s`);
    if (!(await waitUnlessCancelled(waitMs, input.cancelled))) return null;
  }
}

/** A composed message and its volatile parts, to record with the launch. */
export type ComposedPrompt = { text: string; parts: ContextPartRecord[] };

export const composedPrompt = (context: { first: string; parts: ContextPartRecord[] }): ComposedPrompt => ({ text: context.first, parts: context.parts.filter((part) => !part.stable) });

async function runRoleChildOnce(role: ReadOnlyRole, input: RoleLaunch, engine: Engine, earlierThread: SessionId | null): Promise<RoleRun> {
  const folder = input.slot.dir;
  await mkdir(input.dir, { recursive: true });
  // A branch checked out here could be moved by a merge during the run and read as the child's edit.
  const headName = await git(runCommand, folder, ["rev-parse", "--abbrev-ref", "HEAD"]);
  if (headName !== "HEAD") throw new FactoryError("failed", `the ${role}'s folder ${folder} has branch ${headName} checked out; a role child runs at a detached checkout`);
  const systemPromptFile = join(input.dir, SYSTEM_PROMPT_FILE);
  const session = { dir: input.dir, id: input.sessionId };
  // A thread session has no session file: its threads say that it started.
  const isSessionStarted = (await sessionFile(session)) !== null || (await sessionThread(session)) !== null;
  const isFileMissing = await access(systemPromptFile).then(() => false, () => true);
  const isFileDue = !isSessionStarted || isFileMissing;
  const context = await compose(role, { root: folder, rolePrompt: input.rolePrompt, ...(isFileDue ? input.systemMap : undefined) });
  if (isFileDue) await writeFile(systemPromptFile, context.system);
  const systemPrompt = await readFile(systemPromptFile, "utf8");
  const at = new Date().toISOString();
  const parts = launchParts(input, isFileDue, context.parts, systemPromptFile, systemPrompt);
  await recordContext(session, { type: "launch", at, role: input.agentRole, parts });
  await recordAgentLaunch({ handle: input.handle, role: input.agentRole, caller: input.caller, session, at });
  // The folder as it starts. `runCommand`: what a cancel does not stop, so a changed folder is always put back.
  const head = () => git(runCommand, folder, ["rev-parse", "HEAD"]);
  const start = { head: await head(), tree: await snapshotTree(runCommand, folder) };
  const assignment = { role: input.agentRole, agent: input.agent, systemPrompt, session: { dir: input.dir, id: input.sessionId }, values: input.values ?? {}, message: input.prompt };
  const launch = await recordRoleLaunch(input, assignment, parts);
  const startedAt = Date.now();
  const sink = eventSink(input, launch, async (usage) => recordContext(session, { type: "first_answer", cacheShare: cacheHitRate(piUsage(usage)) }));
  const { events, end, handoff, refusal } = await runThread(engine, role, input, assignment, sink, earlierThread);
  const durationMs = Date.now() - startedAt;
  await launch.exited();
  const finish = { head: await head(), tree: await snapshotTree(runCommand, folder) };
  const edited = nulList(await git(runCommand, folder, ["diff", "--name-only", "-z", start.tree, finish.tree]));
  if (finish.head !== start.head) edited.push(`HEAD moved to ${finish.head.slice(0, 12)}`);
  if (edited.length > 0) {
    // The folder is detached: none of these moves a branch.
    for (const args of [["checkout", "--quiet", "--force", "--detach", start.head], ["clean", "-fdq"], ["read-tree", "--reset", "-u", "HEAD", start.tree], ["reset", "--quiet"]]) await git(runCommand, folder, args);
    input.log(`the ${role} changed its worktree (${edited.join(", ")}): put back, its run is void`);
  }
  return { events, end, durationMs, edited, isSystemPromptWritten: isFileDue, handoff, refusal };
}

/** A run's recorded parts: the system prompt as sent (broken down when composed in this run), then its volatile parts. */
function launchParts(input: RoleLaunch, isFileDue: boolean, composed: readonly ContextPartRecord[], systemPromptFile: string, systemPrompt: string): ContextPartRecord[] {
  const stable = isFileDue ? composed.filter((part) => part.stable) : [contextPart(SYSTEM_PROMPT_FILE, systemPromptFile, true, systemPrompt)];
  const promptParts = input.promptParts ?? [];
  const isPromptComposed = input.prompt === promptParts.map((part) => part.text).join("\n\n");
  const message = isPromptComposed ? [] : [contextPart("message", "message", false, input.prompt)];
  return [...stable, ...promptParts, ...message];
}

/** The wave and plan of a role child's run facts: its `facts`, else a wave caller's wave and the plan its role's plan value names. */
function factScope(input: RoleLaunch): { wave: string | null; plan: string | null } {
  if (input.facts !== undefined) return input.facts;
  const { planValue } = ROLES[input.agentRole] as RoleRow;
  return {
    wave: input.caller.kind === "wave" ? input.caller.id : null,
    plan: planValue === undefined ? null : (input.values?.[planValue] ?? null),
  };
}

function recordRoleLaunch(input: RoleLaunch, assignment: Assignment, parts: readonly ContextPartRecord[]): Promise<LaunchRecord> {
  const { wave, plan } = factScope(input);
  const slotWait = slotWaits.get(input.slot) ?? null;
  slotWaits.delete(input.slot);
  return recordLaunch({ agent: input.handle, role: input.agentRole, wave, plan }, assignment, factParts(parts), slotWait);
}

type EventSink = { events: PiEvent[]; deliver: (event: PiEvent) => Promise<void> };

/** Collects a run's events: each is recorded with its launch and passed to `onEvent`; `onFirstAnswer` gets the usage of the first assistant message. */
function eventSink(input: RoleLaunch, launch: LaunchRecord, onFirstAnswer: (usage: unknown) => Promise<void>): EventSink {
  const events: PiEvent[] = [];
  let isAnswered = false;
  const deliver = async (event: PiEvent) => {
    events.push(event);
    launch.observe(event);
    if (!isAnswered && isAssistantEnd(event)) {
      isAnswered = true;
      await onFirstAnswer((event.message as { usage?: unknown }).usage);
    }
    await input.onEvent?.(event);
  };
  return { events, deliver };
}

/** A thread turn that was started: its thread and, once it ended, the turn and its result. */
type StartedTurn = { thread: SessionId; ended: Promise<{ turn: TurnId; result: TurnResult }> };

/**
 * One turn of the session's thread: resumed when `thread.json` names a live one other than `earlierThread`, else
 * started from the role's file. A start the engine or the tool server refuses ends `failed`.
 */
async function runThread(engine: Engine, role: ReadOnlyRole, input: RoleLaunch, assignment: Assignment, { events, deliver }: EventSink, earlierThread: SessionId | null): Promise<RunOutcome> {
  const roleFile = await loadThreadRole(role);
  // A TypeScript schema is plain JSON Schema; only its static type carries no index signature.
  const outputSchema = (input.outputSchema ?? null) as JsonSchema | null;
  const workspace = await threadWorkspace(input);
  const record: ThreadRecord = { role: input.agentRole, systemPrompt: assignment.systemPrompt, values: { ...assignment.values, [AGENT_ROLE_ENV]: input.agentRole }, startedAt: Date.now(), workspace, factoryRoot: ownFactoryRoot };
  const agent = { session: input.sessionId, role: input.agentRole, plan: factScope(input).plan };
  const measurement = measureThreadAgent(input.sessionId, engine);
  const observed = (event: PiEvent) => {
    measurement.observe(event);
    return deliver(event);
  };
  const follow = (thread: SessionId, isNewThread: boolean) => ThreadFollower.follow(engine, thread, { agent, isNewThread, onEvent: observed });
  let follower: ThreadFollower | undefined;
  const hooks: RunHooks = { ...RANGED_READ_HOOKS, ...(input.afterStep === undefined ? {} : { afterStep: input.afterStep }) };
  try {
    let started: StartedTurn;
    try {
      const thread = await resumableThread(engine, input, earlierThread);
      // Before the turn is sent: all that comes after is this run's.
      if (thread !== null) {
        // A turn a dead launcher left running ends before the hooks are attached and the prompt is sent.
        await endLeftRun(engine, thread);
        await attachRunHooks(engine, thread, hooks);
        follower = await follow(thread, false);
        await measurement.follow(thread);
      }
      started = thread === null ? await startThread(engine, { ...roleFile, handoffSchema: outputSchema, hasHandoff: outputSchema !== null }, input, record, hooks) : await resumeThread(engine, thread, input, outputSchema, record);
    } catch (error) {
      const isStartRefused = error instanceof EngineError || error instanceof FactoryError || error instanceof RoleError;
      if (!isStartRefused) throw error;
      return { events, end: { kind: "failed", error: error.message }, handoff: null };
    }
    try {
      follower ??= await follow(started.thread, true);
      // A new thread's process started within the launch, so all it used counts.
      await measurement.follow(started.thread);
      const followed = follower;
      const outcomeOf = async ({ thread, ended }: StartedTurn) => {
        const { turn, result } = await endedOrInterrupted(ended, input.cancelled, () => engine.interrupt(thread));
        await followed.endRun(turn, result);
        const handoff = result.status === "completed" && outputSchema !== null ? (result.output ?? null) : null;
        return { end: threadEnd(result), handoff };
      };
      let outcome = await outcomeOf(started);
      let refusal = await refusalOf(role, input, outcome.handoff);
      for (let correction = 0; refusal !== undefined && correction < MAX_HANDOFF_CORRECTIONS && !input.cancelled(); correction++) {
        const prompt = `Your final answer was refused: ${refusal}\nFix what that names, with your tools where needed, then end the turn with your final structured answer again.`;
        outcome = await outcomeOf(await sendTurn(engine, started.thread, prompt, input, outputSchema));
        // A turn without a handoff leaves the refusal standing.
        if (outcome.handoff !== null) refusal = await refusalOf(role, input, outcome.handoff);
      }
      return { events, ...outcome, refusal };
    } catch (error) {
      // A mid-turn engine failure ends the run `failed`, so the caller still compares and puts back the worktree.
      if (!(error instanceof EngineError || error instanceof FactoryError)) throw error;
      return { events, end: { kind: "failed", error: error.message }, handoff: null };
    }
  } finally {
    // While the thread's process runs: the engine forgets an ended one.
    await measurement.end();
    await follower?.close();
  }
}

/** A new thread of `roleFile` with its first turn; its record is written as its tool grant is bound, before the turn. */
async function startThread(engine: Engine, roleFile: Role, input: RoleLaunch, record: ThreadRecord, hooks: RunHooks): Promise<StartedTurn> {
  const tools = await recordingToolServer({ role: roleFile.name, tools: roleFile.serverTools[TOOL_SERVER_NAME] ?? [] }, record);
  let run: Awaited<ReturnType<typeof runRole>>;
  try {
    run = await runRole(recordingEngine(engine), roleFile, {
      workspace: record.workspace,
      task: input.prompt,
      ...(await threadModel(engine, input.agent)),
      title: input.handle,
      toolServers: [tools.server],
      adaptAgent: await threadAgent(input.agentRole, record.systemPrompt),
      hooks,
      onHandoffUsage: askedUsageRecorder(input),
    });
  } catch (error) {
    await tools.revokeUnsettled();
    throw error;
  }
  const thread = run.session.id;
  await recordSessionThread({ dir: input.dir, id: input.sessionId }, thread);
  // The handoff settles with the turn; the result itself (usage included) is read from the engine.
  const ended = run.handoff.then(
    async (handoff) => {
      const { turn, result } = await endedFirstTurn(engine, thread);
      // Failed, yet with a handoff: the thread gave it when asked after the turn.
      return { turn, result: result.status === "failed" ? { status: "completed" as const, output: handoff as Json, usage: null } : result };
    },
    () => endedFirstTurn(engine, thread),
  );
  return { thread, ended };
}

const askedUsageRecorder = ({ dir, sessionId, agent }: RoleLaunch) => (usage: TurnUsage) => recordAskedUsage({ dir, id: sessionId }, agent.model, usage);

async function endedFirstTurn(engine: Engine, thread: SessionId): Promise<{ turn: TurnId; result: TurnResult }> {
  const [first] = await transcriptItems(engine, thread);
  if (first === undefined) throw new FactoryError("failed", `the thread ${thread} ended its first turn without a transcript`);
  return { turn: first.turn, result: await engine.awaitTurn(first.turn) };
}

async function resumeThread(engine: Engine, thread: SessionId, input: RoleLaunch, outputSchema: JsonSchema | null, record: ThreadRecord): Promise<StartedTurn> {
  await writeThreadRecord(thread, record);
  return sendTurn(engine, thread, input.prompt, input, outputSchema);
}

/** Sends `prompt` as the thread's next turn. */
async function sendTurn(engine: Engine, thread: SessionId, prompt: string, input: RoleLaunch, outputSchema: JsonSchema | null): Promise<StartedTurn> {
  const turn = await engine.send(thread, { message: [{ type: "text", text: prompt }], ...(outputSchema === null ? {} : { outputSchema }) });
  const ended = outputSchema === null ? engine.awaitTurn(turn) : awaitHandoff(engine, thread, turn, outputSchema, askedUsageRecorder(input));
  return { thread, ended: ended.then((result) => ({ turn, result })) };
}

/** Why `input.takeHandoff` refuses `handoff`; undefined when it takes it or there is none. */
async function refusalOf(role: ReadOnlyRole, input: RoleLaunch, handoff: Json | null): Promise<string | undefined> {
  if (handoff === null) return undefined;
  try {
    await input.takeHandoff?.(handoff);
    return undefined;
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    input.log(`the ${role}'s answer was refused: ${error.message}`);
    return error.message;
  }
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

async function attachRunHooks(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void> {
  try {
    await attachAsCreated(engine, thread, hooks);
  } catch (error) {
    // Refused for a thread created without any hook.
    if (!(error instanceof EngineError && error.code === "invalid_input")) throw error;
  }
}

/** `ended`, interrupting the turn once `cancelled()`: an interrupted turn ends too. */
async function endedOrInterrupted<T>(ended: Promise<T>, cancelled: () => boolean, interrupt: () => Promise<void>): Promise<T> {
  let isEnded = false;
  const settled = ended.then(
    () => (isEnded = true),
    () => (isEnded = true),
  );
  while (!isEnded) {
    if (cancelled()) {
      await interrupt();
      break;
    }
    await Promise.race([settled, Bun.sleep(CANCEL_POLL_MS)]);
  }
  return ended;
}

function threadEnd(result: TurnResult): RunEnd {
  if (result.status === "completed") return { kind: "settled", error: null };
  if (result.status === "interrupted") return { kind: "cancelled", error: null };
  return { kind: "failed", error: result.message };
}

/** The session's folder when it points at the run's slot (`withRoleSlot` with a session), else the slot's own folder. */
async function threadWorkspace(input: RoleLaunch): Promise<string> {
  const session = { dir: input.dir, id: input.sessionId };
  return (await lastSlotDir(session)) === input.slot.dir ? sessionFolder(session) : input.slot.dir;
}

/**
 * The tool server's `factory` server for one thread start, recording the new thread as its grant is bound, before
 * the first run. It issues `grant` whatever the places asked of it: the factory's tools are its own.
 * `revokeUnsettled`: after a failed start, revokes the grant unless it was bound or revoked: the machine-wide tool
 * server would keep it for the life of its process (runRole revokes its own failures).
 */
export async function recordingToolServer(grant: { role: string; tools: readonly string[] }, record: ThreadRecord): Promise<{ server: ToolServer; revokeUnsettled(): Promise<void> }> {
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

/** `engine`, naming each session it creates in the lasting record of factory agent threads before anything is sent to it. */
export function recordingEngine(engine: Engine): Engine {
  const createSession: Engine["createSession"] = async (input) => {
    const session = await engine.createSession(input);
    await appendFile(join(factoryHome(), "agent-threads"), `${session.id}\n`, { mode: 0o600 });
    return session;
  };
  return new Proxy(engine, {
    get(target, key) {
      if (key === "createSession") return createSession;
      const value = Reflect.get(target, key);
      return typeof value === "function" ? value.bind(target) : value;
    },
  });
}

async function writeThreadRecord(thread: SessionId, record: ThreadRecord): Promise<void> {
  await writeAtomic(threadRecordPath(thread), JSON.stringify(record));
}

/** The session's thread to resume; null when it has none but `earlierThread` or the engine deleted it. */
async function resumableThread(engine: Engine, input: RoleLaunch, earlierThread: SessionId | null): Promise<SessionId | null> {
  const thread = await sessionThread({ dir: input.dir, id: input.sessionId });
  if (thread === null || thread === earlierThread) return null;
  const isDeleted = await engine.getSession(thread).then(
    () => false,
    (error: unknown) => {
      if (error instanceof EngineError && error.code === "not_found") return true;
      throw error;
    },
  );
  return isDeleted ? null : thread;
}

/** Revokes the thread this call started (its tokens and record); `thread.json` keeps it listed, so its run stays readable. */
async function revokeOwnThread(input: RoleLaunch, earlierThread: SessionId | null): Promise<void> {
  const thread = await sessionThread({ dir: input.dir, id: input.sessionId });
  if (thread === null || thread === earlierThread) return;
  await revokeThread(thread);
}

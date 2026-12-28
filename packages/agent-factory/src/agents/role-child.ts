/**
 * The run of every read-only role child (reviewer, orchestrator, architect, planner, scout, committer): an agent that reads its folder,
 * never changes it. A run is its events, how it ended and its typed handoff.
 * - A run is a thread of the role's definition (`loadThreadRole`, `runRole`) in a reading folder (`withRoleSlot`), bare
 *   and at a detached checkout, never in a pi-slot. A folder it changed is put back and the run reports what it changed
 *   (`edited`); the request's `dependencies` are the folder's `.deps` links
 * - A run whose engine cannot be reached ends `failed` with that reason before anything of it is recorded
 * - A faulty definition shows in one of two ways. What `agentDefinition` refuses (an unreadable or invalid file, a wrong
 *   name, no tools) already throws a `PlaceError` from `compose`, which the callers run for the first message: a run
 *   ends `failed` for it only when its caller did not compose first. What only `agentRole` refuses (an unknown tool,
 *   a layer beside tools) passes `compose` and ends the run `failed`, unrecorded too
 * - A run the provider's error ended is `failed` with it (`threadEnd`); on a rate limit it runs again after a wait
 *   (`rate-limit-wait.ts`), which keeps its reading folder
 * - A first run whose engine service is too old for it waits for a newer one (`startThread`); a cancel meanwhile ends it
 *   `cancelled`, without a thread
 * - Every run appends its agent record (`agent-runs.ts`) before it starts, a rerun included
 * - Its system prompt is a file in its session dir, written when its session starts: a resumed session keeps it
 * - A session's cwd is its folder (`session-move.ts`), pointed at the slot it runs in: a resume in another slot keeps
 *   its prompt cache
 * - Every run records its run facts (`recordThreadLaunch`): its `facts` when given (the scout runner), else wave from a wave
 *   caller and plan from the role's plan value; the wait for the folder, with the reading folders in use and their cap,
 *   goes with the first run in a lease only (`slotWaits`, keyed by the leased slot object)
 * A run's thread:
 * - Workspace: the session's folder when it points at the slot, else the slot folder; never the resolved path
 * - First run of a session: `runRole` on the tier's harness and model (`threadModel`) with the prompt alone, the role's
 *   server tools and the thread's definition the factory's (`startThread`, `thread-launch.ts`). A later run (a rate-limit rerun, the orchestrator's next turns) sends
 *   its prompt to the last thread, never resolved again; a deleted thread starts a new one
 * - Its one run hook ranges an unranged `read` (`rangedReadDecision`). It is fixed when the thread is created and
 *   attached again before a later run is sent; a thread of an earlier release was created without it and runs on so.
 *   `RoleLaunch.afterStep` is attached the same way
 * - A later run first ends what a dead launcher left on the thread: pending messages are taken back and a running turn
 *   is interrupted
 * - `RoleLaunch.handOver` opens the session's turn once per call of `runRoleChild` (`hand-over.ts`), after what a
 *   dead launcher left running ended, also on the earlier thread a one-run role never resumes (revoked too); rate-limit reruns belong to it (`contractHandOver` is its course). A run whose turn broke off
 *   after an accepted hand-over is settled and not run again; a cancelled run, or one that changed its folder, applies none
 * - A resumed thread started without the contract's tool is asked for a JSON text; it shares the store and the limit
 * - A hand-over on either path is recorded as one `hand_over` run fact, unless the run is void or failed for another reason
 * - A handoff `RoleLaunch.takeHandoff` refuses goes back to the thread as the next turn, at most
 *   `MAX_HANDOFF_CORRECTIONS` times; the run then ends with the last refusal (`RoleRun.refusal`)
 * - No place file applies, the user's or the repository's: they are for the user's threads. The `factory` tool grant
 *   is `ROLES`' (`loadThreadRole`, `startThread`)
 * - A role without a contract: the turn's output schema is `RoleLaunch.outputSchema`, which definitions do not hold. A turn that ends without a valid
 *   answer is asked for it outside the conversation (`awaitHandoff`), its cost kept with the session (`recordAskedUsage`)
 * - Its thread record (`tool-server.ts`) is written before each run: in the grant's bind on a new thread. It names the
 *   release that launched the run
 * - Its launch is measured from the engine's figures of the thread (`measureThreadAgent`), until the run ends
 * - Events reach `onEvent` while the turn goes on, in Pi's shapes (`ThreadFollower`, `thread-transcript.ts`);
 *   nothing is written to a session file: views and cost readers read the thread (`agentSessionEntries`); a cancel
 *   interrupts the turn at once
 * - Scout, reviewer, architect, planner and committer calls (`ONE_RUN_ROLES`) each start a new thread, resumed only by their own rate-limit
 *   reruns, and revoke it after: a reviewer's context never holds an earlier review's diff. The session keeps every
 *   thread listed, so each run stays readable
 */
import type { AgentContract } from "agent-definitions/contracts";
import { access, mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { Schema } from "harness-bridge/schema";
import { awaitHandoff, EngineError, PlaceError, RoleRunError, type Engine, type Json, type Awaitable, type JsonSchema, type Role, type RunHooks, type SessionId, type TurnId, type TurnResult, type TurnUsage } from "harness-bridge";
import { agentEngine } from "../base/engine.ts";
import { recordRunFact, type HandOverFact } from "../base/run-facts.ts";
import { canHandOverAgain, handOverRefusals, openHandOver, readHandOver, refuseHandOver, refuseTextAnswer, takeHandOver, type HandOverCheck, type HandOverId, type HandOverOutcome, type TurnHandOver } from "./hand-over.ts";
import { readThreadRecord, revokeThread, threadContract, TOOL_SERVER_NAME, type ThreadRecord } from "./tool-server.ts";
import { git, nulList, snapshotTree } from "../base/git.ts";
import { compose, type ContextInput } from "./context-launcher.ts";
import { loadThreadRole, rangedReadDecision } from "./thread-agent.ts";
import { CANCEL_POLL_MS, forgetWait, noteWait, rateLimitWait, waitForQuota } from "./rate-limit-wait.ts";
import { attachAsCreated, endLeftRun, recordThreadLaunch, startThread, writeThreadRecord, type RecordedLaunch } from "./thread-launch.ts";
import { contextPart, type ContextPartRecord } from "./agent-contexts.ts";
import { rateLimitError, type PiEvent } from "../base/pi-events.ts";
import type { Assignment, RunEnd, SlotWait } from "../pool/launch-record.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { measureThreadAgent } from "../pool/agent-usage.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import type { SlotDependencies } from "../pool/pi-slots-folder.ts";
import { ROLES, type AgentRole, type RoleRow } from "./agent-roles.ts";
import { sessionFile, sessionThread, type AgentCaller } from "./agent-runs.ts";
import { recordAskedUsage, ThreadFollower, transcriptItems } from "./thread-transcript.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { runCommand } from "../base/run.ts";
import { lastSlotDir, moveSession, sessionFolder } from "../base/session-move.ts";
import type { AgentLaunch } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

/** The wait for each leased reading folder, taken by the first run in it: `withRoleSlot`'s callers hand the slot on, not the wait. */
const slotWaits = new WeakMap<PiSlot, SlotWait>();

/** The role child's system prompt in its session dir: written when its session starts, the assignment's `systemPrompt`. */
const SYSTEM_PROMPT_FILE = "system-prompt.md";

const RANGED_READ_HOOKS: RunHooks = { beforeTool: { alsoTools: ["read"], decide: rangedReadDecision } };

/** How often a refused handoff goes back to its thread. */
const MAX_HANDOFF_CORRECTIONS = 2;

type ReadOnlyRole = "reviewer" | "orchestrator" | "architect" | "planner" | "scout" | "explainer" | "committer";

/** Roles whose thread serves one run: revoked when it ends. The others keep theirs for their wave. */
const ONE_RUN_ROLES: ReadonlySet<ReadOnlyRole> = new Set(["scout", "explainer", "reviewer", "architect", "planner", "committer"]);

/**
 * What a run hands over. `apply` takes an accepted value; it refuses by throwing a `FactoryError`, whose text the thread
 * is told, and gets the same id again only when its process died meanwhile. `check` is the receiver's check of a text
 * answer; a call of the contract's tool is checked by the tool.
 */
export type RoleHandOver = TurnHandOver<unknown> & { check?: HandOverCheck<unknown>; apply?: (value: unknown, id: HandOverId) => Awaitable<void> };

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
  /** Its caller has a fallback and must not be held up: a used-up limit ends the run at once instead of waiting for its reset, which may be days away. */
  skipsResetWait?: true;
  /** Aborts the run, or ends a wait for the rate limit or a newer engine service early. */
  cancelled: () => boolean;
  onEvent?: (event: PiEvent) => void | Promise<void>;
  /** What the run hands over by a contract; a role that has one sets neither `outputSchema` nor `takeHandoff`. */
  handOver?: RoleHandOver;
  /** The answer format of a turn; absent: it answers in text. */
  outputSchema?: Schema<unknown> | JsonSchema;
  /** Takes a turn's handoff; refuses it by throwing a `FactoryError` whose text the thread is told. */
  takeHandoff?: (handoff: Json) => Awaitable<void>;
  /** A thread's step hook (`RunHooks.afterStep`). */
  afterStep?: RunHooks["afterStep"];
}

/**
 * A run's events, how it ended, and what it changed in its slot (put back: paths, or that HEAD moved; empty: nothing).
 * `isSystemPromptWritten`: the run (or a rate-limited run before it) wrote the system prompt file, so the child got it.
 * `handOver`: what a launch with `handOver` got; `missing` too for a cancelled run or one that changed its folder.
 * `handoff`: a turn's output, valid against its schema; null for a turn that ended without one.
 * `refusal`: why `takeHandoff` refused the last handoff and no later one was taken.
 */
export interface RoleRun {
  events: PiEvent[];
  end: RunEnd;
  durationMs: number;
  edited: string[];
  isSystemPromptWritten: boolean;
  handOver: HandOverOutcome<unknown>;
  handoff: Json | null;
  refusal?: string;
}

/** How a thread's run ended and what it gave. */
type ThreadOutcome = Pick<RoleRun, "end" | "handOver" | "handoff" | "refusal">;
type RunOutcome = ThreadOutcome & { events: PiEvent[] };

const NO_HAND_OVER = { handOver: { kind: "missing" }, handoff: null } as const;
const SETTLED_END: RunEnd = { kind: "settled", error: null };
const CANCELLED_END: RunEnd = { kind: "cancelled", error: null };

/** The opened turn of one `runRoleChild` call, over all its runs: what its `hand_over` fact tells. */
type HandOverCourse = Pick<HandOverFact, "path" | "wasMissing" | "malformed" | "refused"> & {
  isOpened: boolean;
  /** Null while no run ended for its hand-over: none was expected, or it was cancelled or failed for another reason. */
  outcome: HandOverFact["outcome"] | null;
};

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
 * - A run that ends on a rate limit runs again in the same session and slot after a wait (`rateLimitWait`); once its
 *   retries are used up, or for a used-up limit with `skipsResetWait`, the last run is answered as it is
 * - Null: cancelled between runs
 */
export async function runRoleChild(role: ReadOnlyRole, input: RoleLaunch): Promise<RoleRun | null> {
  let engine: Engine;
  try {
    // A faulty definition shows here, before anything of the run is recorded: it is read once per process.
    loadThreadRole(role);
    engine = await agentEngine(input.log);
  } catch (error) {
    if (!(error instanceof FactoryError || error instanceof PlaceError)) throw error;
    input.log(`the ${role} did not start: ${error.message}`);
    return { events: [], end: { kind: "failed", error: error.message }, durationMs: 0, edited: [], isSystemPromptWritten: false, ...NO_HAND_OVER };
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
  const session = { dir: input.dir, id: input.sessionId };
  // Left by a launcher that died while it waited.
  await forgetWait(session);
  let isSystemPromptWritten = false;
  let retriesUsed = 0;
  const course: HandOverCourse = { isOpened: false, path: "text", wasMissing: false, malformed: 0, refused: 0, outcome: null };
  for (;;) {
    const run = await runRoleChildOnce(role, input, engine, earlierThread, course);
    isSystemPromptWritten ||= run.isSystemPromptWritten;
    const isHandOverDone = input.handOver !== undefined && run.end.kind === "settled";
    const error = isHandOverDone ? null : rateLimitError(run.events);
    const wait = error === null ? null : await rateLimitWait(input.agent.model, retriesUsed);
    if (wait === null || (wait.isForReset && input.skipsResetWait)) {
      if (run.edited.length === 0) await recordHandOver(input, course);
      return { ...run, isSystemPromptWritten };
    }
    input.log(`the ${role} hit a rate limit (${error}): ${wait.text}`);
    await noteWait(session, wait.until);
    const hasWaited = await waitForQuota(wait, input.agent.model, input.cancelled);
    if (!hasWaited) {
      await forgetWait(session);
      return null;
    }
    // Quota came back early: the wait ended now, else the agent would seem silent since before it.
    if (Date.now() < wait.until.getTime()) await noteWait(session, new Date());
    ({ retriesUsed } = wait);
  }
}

/** A composed message and its volatile parts, to record with the launch. */
export type ComposedPrompt = { text: string; parts: ContextPartRecord[] };

export const composedPrompt = (context: { first: string; parts: ContextPartRecord[] }): ComposedPrompt => ({ text: context.first, parts: context.parts.filter((part) => !part.stable) });

async function runRoleChildOnce(role: ReadOnlyRole, input: RoleLaunch, engine: Engine, earlierThread: SessionId | null, course: HandOverCourse): Promise<RoleRun> {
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
  const parts = launchParts(input, isFileDue, context.parts, systemPromptFile, systemPrompt);
  // The folder as it starts. `runCommand`: what a cancel does not stop, so a changed folder is always put back.
  const head = () => git(runCommand, folder, ["rev-parse", "HEAD"]);
  const start = { head: await head(), tree: await snapshotTree(runCommand, folder) };
  const changes = async (): Promise<string[]> => {
    const now = { head: await head(), tree: await snapshotTree(runCommand, folder) };
    const paths = nulList(await git(runCommand, folder, ["diff", "--name-only", "-z", start.tree, now.tree]));
    return now.head === start.head ? paths : [...paths, `HEAD moved to ${now.head.slice(0, 12)}`];
  };
  const assignment = { role: input.agentRole, agent: input.agent, systemPrompt, session, values: input.values ?? {}, message: input.prompt };
  const launch = await recordRoleLaunch(input, assignment, parts);
  const startedAt = Date.now();
  const sink = eventSink(input, launch);
  const isFolderChanged = async () => (await changes()).length > 0;
  const { events, ...outcome } = await runThread(engine, role, input, assignment, sink, earlierThread, course, isFolderChanged);
  const durationMs = Date.now() - startedAt;
  await launch.exited();
  const edited = await changes();
  if (edited.length > 0) {
    // The folder is detached: none of these moves a branch.
    for (const args of [["checkout", "--quiet", "--force", "--detach", start.head], ["clean", "-fdq"], ["read-tree", "--reset", "-u", "HEAD", start.tree], ["reset", "--quiet"]]) await git(runCommand, folder, args);
    input.log(`the ${role} changed its worktree (${edited.join(", ")}): put back, its run is void`);
  }
  return { events, ...outcome, durationMs, edited, isSystemPromptWritten: isFileDue };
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

/** Records the `hand_over` fact of the opened turn; nothing when its runs said nothing about a hand-over. */
async function recordHandOver(input: RoleLaunch, { path, wasMissing, malformed, refused, outcome }: HandOverCourse): Promise<void> {
  if (outcome === null) return;
  // An answer by an output schema is always required.
  const expect = input.handOver?.expect ?? "required";
  const agent = { agent: input.handle, role: input.agentRole, session: input.sessionId, ...factScope(input) };
  await recordRunFact({ fact: "hand_over", at: new Date().toISOString(), ...agent, path, expect, outcome, wasMissing, malformed, refused });
}

function recordRoleLaunch(input: RoleLaunch, assignment: Assignment, parts: readonly ContextPartRecord[]): Promise<RecordedLaunch> {
  const slotWait = slotWaits.get(input.slot) ?? null;
  slotWaits.delete(input.slot);
  return recordThreadLaunch({ handle: input.handle, role: input.agentRole, caller: input.caller, ...factScope(input), assignment, parts, isContextRecorded: true, slotWait });
}

type EventSink = { events: PiEvent[]; deliver: (event: PiEvent) => Promise<void> };

/** Collects a run's events: each is recorded with its launch and passed to `onEvent`. */
function eventSink(input: RoleLaunch, launch: RecordedLaunch): EventSink {
  const events: PiEvent[] = [];
  const deliver = async (event: PiEvent) => {
    events.push(event);
    await launch.observe(event);
    await input.onEvent?.(event);
  };
  return { events, deliver };
}

/** A thread turn that was started: its thread and, once it ended, the turn and its result. */
type StartedTurn = { thread: SessionId; ended: Promise<{ turn: TurnId; result: TurnResult }> };

/** `isOptional`: a turn that ends without an answer is not asked for one. */
type AnswerFormat = { schema: JsonSchema | null; isOptional: boolean };

/** `output`: valid against the turn's schema; `fault`: why its final message was none, also when asking for it gave `output`. */
type EndedTurn = { end: RunEnd; output: Json | null; fault: { kind: "missing" | "malformed"; message: string } | null };

/** A started run as its hand-over goes on in it: the end of its first turn, further turns and what makes it void. */
type Conversation = { first: () => Promise<EndedTurn>; next: (prompt: string) => Promise<EndedTurn>; isFolderChanged: () => Promise<boolean> };

const isRunFailure = (error: unknown): error is EngineError | FactoryError => error instanceof EngineError || error instanceof FactoryError;

/**
 * One turn of the session's thread: resumed when `thread.json` names a live one other than `earlierThread`, else
 * started from the role's definition; a start cancelled while it waits for a newer engine service ends `cancelled`. A start the engine or the tool server refuses ends `failed`.
 */
async function runThread(
  engine: Engine,
  role: ReadOnlyRole,
  input: RoleLaunch,
  assignment: Assignment,
  { events, deliver }: EventSink,
  earlierThread: SessionId | null,
  course: HandOverCourse,
  isFolderChanged: () => Promise<boolean>,
): Promise<RunOutcome> {
  const roleFile = loadThreadRole(role);
  const failed = (error: Error): RunOutcome => ({ events, end: { kind: "failed", error: error.message }, ...NO_HAND_OVER });
  const workspace = await threadWorkspace(input);
  const record: ThreadRecord = { role: input.agentRole, systemPrompt: assignment.systemPrompt, values: { ...assignment.values, [AGENT_VALUE.agentRole]: input.agentRole }, startedAt: Date.now(), workspace, factoryRoot: ownFactoryRoot };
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
    let started: StartedTurn | null;
    let format: AnswerFormat;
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
      // Only now: a call of a left turn must not count for the one opened here.
      await openOnce(engine, input, course, earlierThread);
      course.path = await handOverPath(input, roleFile, thread);
      format = answerFormat(input, course.path);
      started = thread === null ? await startFirstTurn(engine, { ...roleFile, handoffSchema: format.schema, hasHandoff: format.schema !== null }, input, record, hooks) : await resumeThread(engine, thread, input, format, record);
    } catch (error) {
      if (!isRunFailure(error)) throw error;
      return failed(error);
    }
    if (started === null) return { events, end: CANCELLED_END, ...NO_HAND_OVER };
    const { thread } = started;
    const firstTurn = started;
    const endOf = async ({ ended }: StartedTurn): Promise<EndedTurn> => {
      const { turn, result } = await endedOrInterrupted(ended, input.cancelled, () => engine.interrupt(thread));
      await follower?.endRun(turn, result);
      if (format.schema === null) return { end: threadEnd(result), output: null, fault: null };
      const output = result.status === "completed" ? (result.output ?? null) : null;
      return { end: threadEnd(result), output, fault: answerFault(await engine.awaitTurn(turn)) };
    };
    const first = async (): Promise<EndedTurn> => {
      follower ??= await follow(thread, true);
      // A new thread's process started within the launch, so all it used counts.
      await measurement.follow(thread);
      return endOf(firstTurn);
    };
    const next = async (prompt: string) => endOf(await sendTurn(engine, thread, prompt, input, format));
    const conversation: Conversation = { first, next, isFolderChanged };
    try {
      const outcome = input.handOver === undefined ? await schemaHandoff(role, input, conversation, course) : await contractHandOver(role, input, input.handOver, conversation, course);
      return { events, ...outcome };
    } catch (error) {
      // A mid-turn engine failure ends the run `failed`, so the caller still compares and puts back the worktree.
      if (!isRunFailure(error)) throw error;
      return failed(error);
    }
  } finally {
    // While the thread's process runs: the engine forgets an ended one.
    await measurement.end();
    await follower?.close();
  }
}

/**
 * Opens the turn of this `runRoleChild` call, also one that expects no hand-over: it replaces what the session's last
 * turn expected. Before one that expects a hand-over, `earlierThread` is stopped: its late call would count for it.
 */
async function openOnce(engine: Engine, input: RoleLaunch, course: HandOverCourse, earlierThread: SessionId | null): Promise<void> {
  if (course.isOpened) return;
  if (input.handOver !== undefined && earlierThread !== null) await stopEarlierThread(engine, earlierThread);
  await openHandOver({ dir: input.dir, id: input.sessionId }, input.handOver ?? null);
  course.isOpened = true;
}

/** Ends for good the thread of an earlier call, whose launcher may have died while it ran. */
async function stopEarlierThread(engine: Engine, thread: SessionId): Promise<void> {
  // Revoked first: from here on it can call no tool.
  await revokeThread(thread);
  if (!(await isDeleted(engine, thread))) await endLeftRun(engine, thread);
}

/** How the thread hands over: by its contract's tool, or as a JSON text when it was started without one. `thread` null: a new one. */
async function handOverPath(input: RoleLaunch, { serverTools }: Role, thread: SessionId | null): Promise<HandOverFact["path"]> {
  if (input.handOver === undefined) return "text";
  const { name } = input.handOver.contract;
  if (thread !== null) return threadContract(await readThreadRecord(thread), name) === undefined ? "text" : "tool";
  const isGranted = serverTools[TOOL_SERVER_NAME]?.includes(name) ?? false;
  if (!isGranted) throw new FactoryError("failed", `the ${input.agentRole} is to hand over with ${name}, which its factory tools do not name`);
  return "tool";
}

/** The format of the run's final messages; on the text path an optional hand-over is a field the agent can leave out. */
function answerFormat({ outputSchema, handOver }: RoleLaunch, path: HandOverFact["path"]): AnswerFormat {
  // A TypeScript schema is plain JSON Schema; only its static type carries no index signature.
  if (handOver === undefined) return { schema: (outputSchema ?? null) as JsonSchema | null, isOptional: false };
  if (path === "tool") return { schema: null, isOptional: handOver.expect === "optional" };
  const { name, description, schema } = handOver.contract;
  if (handOver.expect === "required") return { schema: schema as JsonSchema, isOptional: false };
  return { schema: { type: "object", properties: { [name]: { ...schema, description } as JsonSchema }, additionalProperties: false }, isOptional: true };
}

/** Why a turn's own final message was no answer; null when it was one, or the turn ended for another reason. */
function answerFault(result: TurnResult): EndedTurn["fault"] {
  if (result.status !== "failed" || result.reason === "error") return null;
  return { kind: result.reason === "output_missing" ? "missing" : "malformed", message: result.message };
}

/** The run of a role that answers by `outputSchema`, or in plain text: a refused answer goes back to the thread. */
async function schemaHandoff(role: ReadOnlyRole, input: RoleLaunch, { first, next }: Conversation, course: HandOverCourse): Promise<ThreadOutcome> {
  course.outcome = null;
  let turn = await first();
  course.wasMissing ||= turn.fault?.kind === "missing";
  let refusal: string | undefined;
  const take = async ({ output, fault }: EndedTurn) => {
    if (fault?.kind === "malformed") course.malformed++;
    // A turn without a handoff leaves the refusal standing.
    if (output === null) return;
    refusal = await refusalOf(role, input, () => input.takeHandoff?.(output));
    if (refusal !== undefined) course.refused++;
  };
  await take(turn);
  for (let correction = 0; refusal !== undefined && correction < MAX_HANDOFF_CORRECTIONS && !input.cancelled(); correction++) {
    turn = await next(refusedAnswerPrompt(refusal));
    await take(turn);
  }
  const isEndedByAnswer = turn.end.kind === "settled" || turn.fault !== null;
  if (input.outputSchema !== undefined && isEndedByAnswer && !input.cancelled()) course.outcome = answerOutcome(turn, refusal);
  return { ...NO_HAND_OVER, end: turn.end, handoff: turn.output, refusal };
}

function answerOutcome({ output, fault }: EndedTurn, refusal: string | undefined): HandOverFact["outcome"] {
  if (refusal !== undefined) return "refused";
  if (output !== null) return "accepted";
  return fault?.kind === "malformed" ? "refused" : "missing";
}

const refusedAnswerPrompt = (reason: string): string =>
  `Your final answer was refused: ${reason}\nFix what that names, with your tools where needed, then end the turn with your final structured answer again.`;

/**
 * The run of a role that hands over by a contract: an accepted hand-over is applied, what cannot be applied goes back to
 * the thread up to the limit, a required one that is missing is asked for once.
 */
async function contractHandOver(role: ReadOnlyRole, input: RoleLaunch, handOver: RoleHandOver, { first, next, isFolderChanged }: Conversation, course: HandOverCourse): Promise<ThreadOutcome> {
  const session = { dir: input.dir, id: input.sessionId };
  const { contract, expect, apply } = handOver;
  course.outcome = null;
  let turn = await endedOrFailed(first());
  for (;;) {
    const isCancelled = input.cancelled() || turn.end.kind === "cancelled";
    if (isCancelled) return { ...NO_HAND_OVER, end: CANCELLED_END };
    const isVoid = await isFolderChanged();
    const answer = isVoid || course.path === "tool" ? null : await takeTextAnswer(input, handOver, turn, course);
    const outcome = await readHandOver(session, contract);
    // Settled also when the turn broke off after the accepted call: a rerun would find that call in the opened turn.
    if (isVoid) return { ...NO_HAND_OVER, end: outcome.kind === "accepted" ? SETTLED_END : turn.end };

    let refusal = answer !== null && outcome.kind === "refused" ? outcome.reason : undefined;
    if (outcome.kind === "accepted") {
      refusal = await refusalOf(role, input, () => apply?.(outcome.value, outcome.id));
      if (refusal !== undefined) await refuseHandOver(session, outcome.id, refusal);
    }
    const canCallAgain = await canHandOverAgain(session);
    if (refusal !== undefined && canCallAgain) {
      const prompt = course.path === "text" ? refusedAnswerPrompt(refusal) : `Your ${contract.name} was refused: ${refusal}\nFix what that names, with your tools where needed, then call ${contract.name} again.`;
      turn = await endedOrFailed(next(prompt));
      continue;
    }
    // The text path's turns were asked already (`awaitHandoff`).
    const isAskDue = course.path === "tool" && turn.end.kind === "settled" && outcome.kind === "missing" && expect === "required" && !course.wasMissing;
    if (isAskDue) {
      course.wasMissing = true;
      turn = await endedOrFailed(next(`Your turn ended without ${contract.name}, which hands over your result: call it now, then end the turn.`));
      continue;
    }

    const last: HandOverOutcome<unknown> = refusal === undefined ? outcome : { kind: "refused", reason: refusal };
    const isDecided = last.kind === "accepted" || !canCallAgain;
    const end = isDecided || turn.fault !== null ? SETTLED_END : turn.end;
    Object.assign(course, await handOverRefusals(session));
    if (end.kind === "settled") course.outcome = last.kind;
    return { end, handOver: last, handoff: null };
  }
}

/** Stores what the thread answered as a JSON text like a call of the contract's tool; null: it handed over nothing. */
async function takeTextAnswer(input: RoleLaunch, { contract, expect, check }: RoleHandOver, { output, fault }: EndedTurn, course: HandOverCourse): Promise<Json | null> {
  const session = { dir: input.dir, id: input.sessionId };
  if (fault?.kind === "malformed") await refuseTextAnswer(session, fault.message);
  if (fault?.kind === "missing" && expect === "required") course.wasMissing = true;
  const answer = expect === "required" ? output : ((output as Record<string, Json> | null)?.[contract.name] ?? null);
  if (answer === null) return null;
  const values = input.values ?? {};
  await takeHandOver(session, contract, answer, (value, given) => check?.(value, { values, given }));
  return answer;
}

/** The turn's end; one the engine broke off is `failed`: what the agent called before is still read. */
async function endedOrFailed(ended: Promise<EndedTurn>): Promise<EndedTurn> {
  try {
    return await ended;
  } catch (error) {
    if (!isRunFailure(error)) throw error;
    return { end: { kind: "failed", error: error.message }, output: null, fault: null };
  }
}

/** A new thread of `roleFile` with its first turn; null: cancelled before the engine could start it. */
async function startFirstTurn(engine: Engine, roleFile: Role, input: RoleLaunch, record: ThreadRecord, hooks: RunHooks): Promise<StartedTurn | null> {
  const run = await startThread(engine, {
    roleFile,
    agentRole: input.agentRole,
    agent: input.agent,
    systemPrompt: record.systemPrompt,
    message: input.prompt,
    title: input.handle,
    session: { dir: input.dir, id: input.sessionId },
    record,
    handOverContract: input.handOver?.contract,
    hooks,
    onHandoffUsage: askedUsageRecorder(input),
    onEngineWait: (reason) => input.log(`the ${input.agentRole} waits to start: ${reason}`),
    cancelled: input.cancelled,
  });
  if (run === null) return null;
  const thread = run.session.id;
  // The handoff settles with the turn; the result itself (usage included) is read from the engine.
  const ended = run.handoff.then(
    async (handoff) => {
      const { turn, result } = await endedFirstTurn(engine, thread);
      // Failed, yet with a handoff: the thread gave it when asked after the turn.
      return { turn, result: result.status === "failed" ? { status: "completed" as const, output: handoff as Json, usage: null } : result };
    },
    async (error: unknown) => {
      const { turn, result } = await endedFirstTurn(engine, thread);
      // Only the error tells that asking for the handoff failed too.
      const message = error instanceof RoleRunError ? error.message : undefined;
      return { turn, result: result.status === "failed" && message !== undefined ? { ...result, message } : result };
    },
  );
  return { thread, ended };
}

const askedUsageRecorder = ({ dir, sessionId, agent }: RoleLaunch) => (usage: TurnUsage) => recordAskedUsage({ dir, id: sessionId }, agent.model, usage);

async function endedFirstTurn(engine: Engine, thread: SessionId): Promise<{ turn: TurnId; result: TurnResult }> {
  const [first] = await transcriptItems(engine, thread);
  if (first === undefined) throw new FactoryError("failed", `the thread ${thread} ended its first turn without a transcript`);
  return { turn: first.turn, result: await engine.awaitTurn(first.turn) };
}

async function resumeThread(engine: Engine, thread: SessionId, input: RoleLaunch, format: AnswerFormat, record: ThreadRecord): Promise<StartedTurn> {
  await writeThreadRecord(thread, record);
  const isWithoutTool = input.handOver !== undefined && format.schema !== null;
  const prompt = isWithoutTool ? `${input.prompt}\n\n${textEnding(input.handOver!.contract, format)}` : input.prompt;
  return sendTurn(engine, thread, prompt, input, format);
}

/** Tells a thread without the contract's tool how its turn ends. */
function textEnding({ name }: AgentContract<unknown>, { isOptional }: AnswerFormat): string {
  if (isOptional) return `On this run ${name} is no tool: end the turn with a final structured answer that holds its parameters as ${name}, or an empty object when there is nothing to hand over.`;
  return `On this run ${name} is no tool: end the turn with its parameters as your final structured answer.`;
}

/** Sends `prompt` as the thread's next turn. */
async function sendTurn(engine: Engine, thread: SessionId, prompt: string, input: RoleLaunch, { schema, isOptional }: AnswerFormat): Promise<StartedTurn> {
  const turn = await engine.send(thread, { message: [{ type: "text", text: prompt }], ...(schema === null ? {} : { outputSchema: schema }) });
  const resultOf = async (): Promise<TurnResult> => {
    const result = await engine.awaitTurn(turn);
    const isLeftOut = isOptional && answerFault(result)?.kind === "missing";
    return schema === null || isLeftOut ? result : awaitHandoff(engine, thread, turn, schema, askedUsageRecorder(input));
  };
  return { thread, ended: resultOf().then((result) => ({ turn, result })) };
}

/** Why `take`, the caller's effect of an answer, refuses it; undefined when it takes it. */
async function refusalOf(role: ReadOnlyRole, input: RoleLaunch, take: () => Awaitable<void>): Promise<string | undefined> {
  try {
    await take();
    return undefined;
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    input.log(`the ${role}'s answer was refused: ${error.message}`);
    return error.message;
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
  if (result.status === "completed") return SETTLED_END;
  if (result.status === "interrupted") return CANCELLED_END;
  return { kind: "failed", error: result.message };
}

/** The session's folder when it points at the run's slot (`withRoleSlot` with a session), else the slot's own folder. */
async function threadWorkspace(input: RoleLaunch): Promise<string> {
  const session = { dir: input.dir, id: input.sessionId };
  return (await lastSlotDir(session)) === input.slot.dir ? sessionFolder(session) : input.slot.dir;
}

/** The session's thread to resume; null when it has none but `earlierThread` or the engine deleted it. */
async function resumableThread(engine: Engine, input: RoleLaunch, earlierThread: SessionId | null): Promise<SessionId | null> {
  const thread = await sessionThread({ dir: input.dir, id: input.sessionId });
  if (thread === null || thread === earlierThread) return null;
  return (await isDeleted(engine, thread)) ? null : thread;
}

function isDeleted(engine: Engine, thread: SessionId): Promise<boolean> {
  return engine.getSession(thread).then(
    () => false,
    (error: unknown) => {
      if (error instanceof EngineError && error.code === "not_found") return true;
      throw error;
    },
  );
}

/** Revokes the thread this call started (its tokens and record); `thread.json` keeps it listed, so its run stays readable. */
async function revokeOwnThread(input: RoleLaunch, earlierThread: SessionId | null): Promise<void> {
  const thread = await sessionThread({ dir: input.dir, id: input.sessionId });
  if (thread === null || thread === earlierThread) return;
  await revokeThread(thread);
}

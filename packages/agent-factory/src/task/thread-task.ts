/**
 * A task's coder or documenter as an engine thread (contract thread-coders): the task flow the factory Pi extension runs for
 * a Pi coder (`pi/task-session.ts`), run by the task runner (`runner.ts`) over harness-bridge run hooks, on the same
 * operations (`ops.ts`).
 * - The thread starts from its role's definition (`loadThreadRole`, `runRole`) on the tier's harness, with the task's model and thinking (`threadModel`),
 *   the definition made the factory's (`thread-agent.ts`): its system prompt is the factory's, the repository's coder
 *   prompt and the worktree section, its first message the task alone. One thread per task session (`thread.json`), kept for every later run; a later runner attaches its hooks
 * - The slot gets the coder's scratch folder (`createScratchFolder`) before any run
 * - No place file applies. A message to an existing thread is never resolved again
 * - A faulty definition that `loadThreadRole` meets here blocks the task (`agent_error`). In the standard lane
 *   `runner.ts` composes first: what `agentDefinition` refuses ends the runner before this module runs, so a task start
 *   is refused, its runner not having started. In the fast lane `compose` reads no definition; what only `agentRole`
 *   refuses (an unknown tool, a layer beside tools) passes it in both lanes
 * - Workspace: the session's folder pointed at the leased slot, so the thread's path holds in any slot
 * - A passed round's commit message is asked outside the conversation (`askThreadFor`), so no later round pays for it; the
 *   ask runs as a turn of the thread, with the tool `commit_message`, only when that gives no accepted message or a message
 *   for the coder joins it. A thread started without the tool is asked outside only: a message then gets a round of its own
 * - A task that ran before and has no thread (its session ran on a Pi process, or the thread was deleted) starts one whose
 *   first message is the task's (`coderFirstMessage`), then the message at hand
 * - The task log (the session file: Pi's header and the factory's entries) has one writer, this process; no transcript
 *   item goes there. Each `factory-*` entry signals the task's change (`signalTaskChanged`); a message to the coder does not
 * - Every text the factory gives the coder is logged as `custom_message` before the thread takes it, with exactly the
 *   content it takes: the task timeline tells the factory's texts from the supervisor's by it
 * - What a message does by the task's state is `routeMessage`'s (`ops.ts`); this host refuses with an `OpResult`. One
 *   refused because the wave's task is done becomes a note of the wave (`noteUndelivered`)
 *   A message for the coder is delivered at once: a new run, steered into the active run, or, inside a run end, the
 *   `continue` of that run end. One that waits when a round's steps end gets a round of its own (`hasPendingMessages`).
 *   Feedback a run end drops (the task rests) stays in the log only.
 *   Each message taken is logged as `factory-message`, which tells it from the factory's own deliveries (`followUpMessages`)
 * - Messages of agents, supervisors and the owner come from the coder's pool (`coder-inbox.ts`), fetched after the
 *   command, on the task's signal, at a run end's start and once its steps ran, before the runner leaves and every `FETCH_INTERVAL_MS`. The runner's
 *   inbox file holds the factory's own words; a line or argument with a sender line is an older release's and is first
 *   posted into the pool. `/factory messages` does nothing itself: the fetch after it takes the task up, or none does
 * - A question of the coder pauses the task while the pools hold it open: asked after a step that called the pool tool
 *   and at each run end, before the round's steps. An answer that is there by then goes on in the same round. Pools that
 *   cannot be reached at a run end block the task as a lost engine does
 * - A factory word still waiting then (a contract note, a sync, a notice) goes to the coder in one more run before the
 *   pause: it is kept nowhere else, while a pool message stays unconfirmed and comes with the answer. A text that may
 *   hold both, as sent texts are joined, counts as a factory word
 * - At a run end: what the old tools left in the outbox is posted, then the round's steps and, for a passed round, its
 *   merge run before the hook answers
 * - The coder hands over with `coder_done` (`coder-hand-over.ts`): its turn is opened before a message goes out (`nextMessage`),
 *   the accepted call logged at each run end and as a runner starts, a missing one asked for before the round's steps, unless
 *   a message waits that gets the next round. A run that broke off right after the accepted call counts as ended. A thread
 *   started without the tool reports in prose
 * - Guards, as on Pi: `beforeTool` refuses a write outside the worktree (`worktreeRefusal`), every gated call after the output stop but `coder_done`, and an ask that could not end the turn
 *   (`askTurnRefusal`); it ranges an unranged `read` (`rangedReadDecision`)
 * - Between steps (`afterStep`), as Pi's `turn_end`: a pausing question ends the turn; else the coder reads a sync of its
 *   worktree and its output limit's report or stop (`boundaryDrafts`). The step after the stop ends the turn,
 *   unless its hand-over was refused and may be corrected, and the round ends blocked with `OUTPUT_LIMIT_REASON`. A run end does the same for the run's last answer, continuing
 *   the run. A thread created without `afterStep` (an earlier release's) has the run ends alone
 * - A step that ends the turn takes the pending messages back: the engine would start a turn of its own with them. The
 *   run end sends them in the next run, reopening the task it rests unless a question pauses it. A step that failed ends the turn the same way. A
 *   cancelled or interrupted run sends nothing more
 * - A task that lost the engine (`isEngineLoss`: the service or the thread's Pi process gone) blocks with
 *   `ENGINE_REASON_PREFIX`, not `agent_error`: its wave blocks and `waves.retry` continues it on its thread
 * - A service that stays away reports no run end: `onFollowLost` rests the task then, `cancelled` if it was being
 *   cancelled
 * - A start that waits for a newer engine service (`startThread`) counts as an active run, during which commands and
 *   messages are still taken. A cancel or stop ends it, and the task rests as after a run that was aborted
 * - A turn a lost runner left running is interrupted before the hooks are attached: no work of it counts, and no cancel
 * - A run end first carries the round on: a rate-limited run runs again after a wait (`agents/rate-limit-wait.ts`), which
 *   the task's `running` state names as its reason. A longer wait for a known reset gives the pi-slot up (`waitWithoutSlot`):
 *   the session's folder points nowhere meanwhile, and may point at another slot after it
 * - A new run's message also carries a sync (Pi's `before_agent_start`)
 * - The wait for the task's rest reads the log for its state only on the task's signal, a new inbox line, a run's start or
 *   end, and every `CHECK_INTERVAL_MS` in case one was missed
 * - The output limits count the finished runs from the session's entries (`agentSessionEntries`), read once per run,
 *   plus one entry per step of the active run, made of the step itself: its events arrive too late. A telling is a
 *   `custom_message` in the log, so a later runner sees it
 * - The thread's runs reach `onEvent` while they go on (`ThreadFollower`), which also records their run facts
 * - A runner stopped for a requested cancel kills its round's or merge's commands and waits for what they record: whoever
 *   completes the cancel then finds the outcome of a merge, and nothing is recorded after it
 * - `cancelWithoutRunner` cancels a task no runner works through the same log and signal, with neither slot nor thread
 * - The runner's measurement follows the thread before a run is sent to it and reads it at each run end
 */
import { appendFileSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { CODER_DONE, COMMIT_MESSAGE } from "agent-definitions/contracts";
import { EngineError, type Engine, type RunEnd, type RunEndDecision, type RunHooks, type RunStep, type SessionId, type StepDecision, type ToolCallRequest, type ToolDecision, type TurnId, type TurnResult } from "harness-bridge";
import type { PoolMessage } from "harness-bridge/message-pools";
import { TURN_LEFT_WITHOUT_END } from "harness-bridge/pi";
import { RATE_LIMIT_WAIT_REASON, type AgentLaunch, type NoteData, type State, type TaskRole } from "../answers.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { sessionEntries, sessionFile, sessionThread } from "../agents/agent-runs.ts";
import { rateLimitWait, waitForQuota, timeText } from "../agents/rate-limit-wait.ts";
import { attachAsCreated, endLeftRun, startThread, takeBackPending, writeThreadRecord } from "../agents/thread-launch.ts";
import { agentSessionEntries, askThreadFor, bareToolName, modelRequests, SERVER_TOOL_PREFIX, ThreadFollower, transcriptItems } from "../agents/thread-transcript.ts";
import { isMessageTool, MESSAGE_TOOL_NAME } from "../agents/session-figures.ts";
import { messageData } from "../agents/messages.ts";
import { loadThreadRole, rangedReadDecision } from "../agents/thread-agent.ts";
import { readThreadRecord, threadContract, type ThreadRecord } from "../agents/tool-server.ts";
import { rateLimitError, type PiEvent } from "../base/pi-events.ts";
import { viewEngine } from "../base/engine.ts";
import { recordTimeoutsIn } from "../base/run.ts";
import { moveSession, sessionFolder } from "../base/session-move.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { errorText, fileStamp, jsonLines, oneLine } from "../base/util.ts";
import type { ThreadMeasurement } from "../pool/agent-usage.ts";
import { COMMIT_MESSAGE_QUESTION } from "./commitmsg.ts";
import { createCoderHandOver, HAND_OVER_ASK_TYPE } from "./coder-hand-over.ts";
import { type CoderHost, openCoderInbox, PoolsUnreachableError, recordAnswerWait } from "./coder-inbox.ts";
import { coderFirstMessage, DONE_REFUSAL, MERGING_REFUSAL } from "./launch.ts";
import {
  askSupervisor,
  cancelLeftTask,
  conflictMessage,
  endRound,
  endState,
  finishMerge,
  hasChangedSince,
  newTaskSession,
  record,
  resumeAnswered,
  resumeTask,
  routeMessage,
  runTaskVerb,
  settleRun,
  startRun,
  taskFiles,
  worktreeSection,
  type CommitAsk,
  type OpResult,
  type OpsDeps,
  type RecordingDeps,
} from "./ops.ts";
import { completeLines, inboxLineText, readFactoryStates, readInboxOffset, writeInboxOffset } from "./session-inbox.ts";
import { messageRoundDrafts, type RoundResult } from "./pipeline.ts";
import { createScratchFolder } from "./prepare-branch.ts";
import { boundaryDrafts, isOutputStopped, OUTPUT_LIMIT_REASON, outputStopRefusal, type SessionEntry, stepEntry } from "./output-limits.ts";
import { COMMIT_ASK_TYPE, ENGINE_REASON_PREFIX, isResting, rebuild, type Draft, type Snapshot } from "./state.ts";
import { isCancelRequested, readTask, signalTaskChanged, taskChangedPath, type TaskRecord } from "./tasks.ts";
import { askTurnRefusal, hasUndrainedAsk, olderMessage, type OlderMessage } from "./tool-outbox.ts";
import type { SyncRecords } from "../central-worktree/central.ts";
import { boundarySync, syncDraft, worktreeRefusal } from "./worktree-sync.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

/** The commands that start from a resting state and must leave it before the runner may end. */
const LEAVES_REST = /^\/factory\s+(retry|reviewed)(\s|$)/;

/** How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log. */
export const NEWS_POLL_MS = 50;
/** How often a runner reads the task's state without any news: the safety net for a missed signal. */
const CHECK_INTERVAL_MS = 2000;
/** How often a runner fetches the coder's messages without any news: the safety net for a missed signal, and the retry of a failed fetch. */
export const FETCH_INTERVAL_MS = 30_000;

/** Whether a thrown error, or the result a run ended with, says that the engine is gone or cannot be reached. */
function isEngineLoss(failure: unknown): boolean {
  if (failure instanceof EngineError) return failure.code === "unavailable";
  const result = failure as Partial<Extract<TurnResult, { status: "failed" }>> | null;
  // Without the pools the coder can neither ask nor be answered: `waves.retry` continues it as after a lost engine.
  if (failure instanceof PoolsUnreachableError) return true;
  return result?.status === "failed" && result.message === (TURN_LEFT_WITHOUT_END as { message: string }).message;
}

/** The reason of a task blocked because it lost the engine, or the message pools without which its coder cannot ask. */
export const engineReason = (message: string): string => `${ENGINE_REASON_PREFIX}${oneLine(message)}`;

/** How long a cancel waits for the engine to end a turn a dead runner left: the task is cancelled either way. */
const LEFT_TURN_LIMIT_MS = 2000;

const FACTORY_COMMAND = "/factory ";
/** Asks a runner to do what the coder's waiting messages ask for, which it does after every command. */
export const MESSAGES_COMMAND = "/factory messages";
const MESSAGE_TOOL = `${SERVER_TOOL_PREFIX}${MESSAGE_TOOL_NAME}`;
const ASK_TOOL = `${SERVER_TOOL_PREFIX}factory_ask_supervisor`;
const RUN_DONE: RunEndDecision = { action: "done" };
const RATE_LIMIT_RERUN_MESSAGE = "Your last run ended on the provider's rate limit. Continue where you left off.";
const SLOT_GIVEN_UP_NOTICE = "Your worktree's folder was given up meanwhile: your changes are committed on your branch, files git ignores and `.factory-scratch` may be gone, and an app you claimed is released.";
/** A shorter wait keeps the pi-slot: leasing and preparing a folder again is not worth it. */
const MIN_WAIT_WITHOUT_SLOT_MS = 10 * 60_000;

type FactoryMessage = { customType: string; content: string; display: boolean };

export interface ThreadTaskInput {
  engine: Engine;
  taskId: string;
  role: TaskRole;
  /** The task's session: its log and its thread live in its dir. */
  session: AgentSession;
  /** The leased pi-slot's checkout the task works in. */
  slotDir: string;
  /**
   * Runs `wait` with the pi-slot given up, unless some of the task's work cannot be committed; answers the checkout the
   * task goes on in, null when `wait` answered false or `isCancelled()` turned true while it queued for a slot.
   */
  waitWithoutSlot: (wait: () => Promise<boolean>, isCancelled: () => boolean) => Promise<{ slotDir: string; wasGivenUp: boolean } | null>;
  agent: AgentLaunch;
  /** The factory's composed system prompt. */
  systemPrompt: string;
  /** The runner's inbox: the factory's commands and words while the runner holds the task. */
  inboxPath: string;
  wave: OpsDeps["wave"];
  seat: CoderHost["seat"];
  retitle: OpsDeps["retitle"];
  /** Keeps a message the done wave task refuses: it was accepted, so its sender believes it arrived. */
  noteUndelivered: (waveId: string, message: string) => Promise<void>;
  /** What the records of plans and waves tell of the commits a sync of the worktree brings in. */
  syncRecords: SyncRecords;
  /** The follow-ups of the task's changed contracts for the coder's next run, null when none. */
  contractNotes: () => Promise<string | null>;
  /** The Pi events of the coder's runs, each once, while they go on (contract factory-thread-agents, events). */
  onEvent: (event: PiEvent) => void;
  /** Of this launch; the runner gives it the events and ends it. */
  measurement: ThreadMeasurement;
  /** Ends the runner's wait and interrupts an active run. */
  signal: AbortSignal;
}

/** Differs from an earlier look once the task was signalled (`signalTaskChanged`) or its inbox written since. */
function taskNewsStamp(taskId: string, inboxPath: string): string {
  return `${fileStamp(taskChangedPath(taskId))} ${fileStamp(inboxPath)}`;
}

/**
 * Runs `argument` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
 * left its rest, giving the coder's messages and the inbox's lines meanwhile; resolves with the runner's exit code.
 */
export async function runThreadTask(input: ThreadTaskInput, argument: string): Promise<number> {
  const { session } = input;
  let olderArgument: OlderMessage | null = olderMessage(argument);
  const command = olderArgument === null ? argument : MESSAGES_COMMAND;
  let states = await readFactoryStates(session.dir, session.id);
  const startCount = states.count;
  // A thread that starts now, on a task that ran before, knows nothing of it: its session ran on a Pi of its own, or
  // its thread was lost.
  const task = await openThreadTask(input, startCount > 0);
  const isPlain = !command.trimStart().startsWith("/");
  const mustLeave = isPlain || LEAVES_REST.test(command.trim());
  const commandResult = await task.command(command);
  if (!commandResult.ok) console.error(`runner: factory: ${commandResult.error}`);
  let inboxOffset = await readInboxOffset(input.inboxPath);
  let seenNews: string | undefined;
  let nextCheckAt = 0;
  let nextFetchAt = 0;
  let nextTakeOverAt = 0;
  /** Whether the inbox is read without news: its last read left or sent lines, or was held back by `olderArgument`. */
  let isInboxPending = true;
  const hasLeftRest = (): boolean => !mustLeave || states.count > startCount;
  /** Whether the pools could be asked; a failure is logged and tried again at the interval. */
  const fetchMessages = async (): Promise<boolean> => {
    nextFetchAt = Date.now() + FETCH_INTERVAL_MS;
    return isDone("fetching the coder's messages", () => task.fetchMessages(commandResult.ok && hasLeftRest()));
  };
  /** Posts a message of an older release and gives it to the coder; false: the pools cannot be reached, it is tried again. */
  const takeOver = async (message: OlderMessage): Promise<boolean> => {
    if (Date.now() < nextTakeOverAt) return false;
    const isPosted = await isDone("posting an older release's message", () => task.takeOverMessage(message));
    if (isPosted) await fetchMessages();
    else nextTakeOverAt = Date.now() + FETCH_INTERVAL_MS;
    return isPosted;
  };
  while (!input.signal.aborted) {
    await Bun.sleep(NEWS_POLL_MS);
    // Taken before the read: what changes during it is news for the next pass.
    const news = `${task.isRunActive()} ${taskNewsStamp(input.taskId, input.inboxPath)}`;
    const hasNews = news !== seenNews;
    const isCheckDue = hasNews || Date.now() >= nextCheckAt;
    if (isCheckDue) {
      seenNews = news;
      nextCheckAt = Date.now() + CHECK_INTERVAL_MS;
      states = await readFactoryStates(session.dir, session.id);
    }
    if (olderArgument !== null && (await takeOver(olderArgument))) olderArgument = null;
    if (hasNews || Date.now() >= nextFetchAt) await fetchMessages();
    const { last } = states;
    // Into an active run while the task runs; at rest a line opens the next run, once this runner's command left rest.
    const isInboxOpen = last !== undefined && (task.isRunActive() ? last.state === "running" : isResting(last.state) && hasLeftRest() && commandResult.ok);
    // Read after the state: a line sent before the task came to rest is seen before the runner ends.
    const isInboxRead = olderArgument === null && (isCheckDue || isInboxPending);
    const lines: Awaited<ReturnType<typeof completeLines>> = isInboxRead ? await completeLines(input.inboxPath, inboxOffset) : [];
    isInboxPending = olderArgument !== null || lines.length > 0;
    let unsent = lines.length;
    for (const { line, start, end } of lines) {
      const text = inboxLineText(line);
      const older = text === undefined ? null : olderMessage(text);
      // Its offset is stored once it is in the pool: posted again under its derived id, it is stored once.
      if (older !== null && !(await takeOver({ ...older, offset: start }))) break;
      if (older === null && text !== undefined && !isInboxOpen) break;
      // The offset is stored before another line goes out: it is never sent twice, by this runner or the next.
      await writeInboxOffset(input.inboxPath, end);
      inboxOffset = end;
      unsent -= 1;
      if (older === null && text !== undefined) await task.command(text);
    }
    // What was sent may have changed the state.
    if (unsent < lines.length || task.isRunActive()) continue;
    // A refused command changed nothing: an unsent line goes with the next runner (`messageTask`).
    if (!commandResult.ok && olderArgument === null) break;
    // A line that cannot go out yet keeps the runner; one that comes after its end goes with the next runner.
    if (unsent > 0 || olderArgument !== null) continue;
    if (last === undefined || !isResting(last.state) || !hasLeftRest()) continue;
    // A message may have come without a signal; without the pools the tool server's next look finds it.
    await fetchMessages();
    if (!task.isRunActive()) break;
  }
  if (input.signal.aborted) await task.stop();
  await task.close();
  return 0;
}

/** Runs `step`; a failure is logged as one of `what`. */
async function isDone(what: string, step: () => Promise<void>): Promise<boolean> {
  try {
    await step();
    return true;
  } catch (error) {
    console.error(`runner: ${what}: ${errorText(error)}`);
    return false;
  }
}

interface ThreadTask {
  /** A `/factory` verb or a message for the coder, as the factory Pi extension takes them. */
  command(text: string): Promise<OpResult>;
  /** Gives the coder the messages of its pool; `mayTakeUp`: also when that starts a task at rest. */
  fetchMessages(mayTakeUp: boolean): Promise<void>;
  /** Posts a message of an older release into the coder's pool. */
  takeOverMessage(message: OlderMessage): Promise<void>;
  /** A run of the thread is active or about to start. */
  isRunActive(): boolean;
  /** Interrupts the active run; for a requested cancel also ends the round's steps or merge at work. */
  stop(): Promise<void>;
  close(): Promise<void>;
}

/**
 * The task of the session's log, its thread's hooks attached when it has a thread. With `hasRunBefore`, a new thread's
 * first message opens with the task as a fresh start would be told.
 */
async function openThreadTask(input: ThreadTaskInput, hasRunBefore: boolean): Promise<ThreadTask> {
  const { engine, session } = input;
  const enterSlot = async (slotDir: string): Promise<void> => {
    await moveSession(session, await sessionFile(session), slotDir);
    await createScratchFolder(slotDir);
  };
  await enterSlot(input.slotDir);
  const workspace = sessionFolder(session);
  const log = await openTaskLog(session, workspace);
  const taskRecord = await readTask(input.taskId);
  const taskSession = newTaskSession();
  const threadRecord: ThreadRecord = {
    role: input.role,
    systemPrompt: input.systemPrompt,
    values: { [AGENT_VALUE.taskSession]: "1", [AGENT_VALUE.agentRole]: input.role, [AGENT_VALUE.taskId]: input.taskId },
    startedAt: Date.now(),
    workspace,
    factoryRoot: ownFactoryRoot,
  };
  let thread: SessionId | null = null;
  /** The hand-over tools the thread was started with: a new one has all. */
  let handOverTools: readonly string[] = [CODER_DONE.name, COMMIT_MESSAGE.name];
  const hasCoderDone = () => handOverTools.includes(CODER_DONE.name);
  /** Texts for the coder not yet sent, joined into one message. */
  const outgoing: string[] = [];
  let isRunActive = false;
  let isInRunEnd = false;
  /** Settles once the steps of the last run end are through. */
  let runEnd: Promise<void> | undefined;
  /** A step ended the turn: messages wait for its run end. */
  let isTurnStopped = false;
  /** It ended for a question that was open then. */
  let isStoppedOnQuestion = false;
  /** A question pauses the task as soon as the coder has read the factory's words: the next step looks for it. */
  let isPauseDue = false;
  /** The texts that are one pool message and nothing else: the pools keep them until the coder has read them. */
  const poolTexts = new Set<string>();
  /** The inputs of the active run's calls of the pool tool, by call id: a step names its calls only. */
  const messageCalls = new Map<string, ToolCallRequest["input"]>();
  let sending = Promise.resolve();
  /** Resolves once the thread's start waits for a newer engine service; a new one after each start. */
  let engineWait = Promise.withResolvers<void>();
  let commitAsk: CommitAsk | undefined;
  /** The round the output stop was told in. */
  let stoppedRound: number | null = null;
  let rateLimitRetriesUsed = 0;
  /** What the output limits count while the run `turn` is active; `countedTokens`: its output already in `entries`. */
  let activeRun: { turn: TurnId; entries: SessionEntry[]; countedTokens: number } | undefined;

  const isStopping = (): boolean => taskSession.runner.cancelled || input.signal.aborted;

  /** The texts given so far are sent, or wait for a start that can take hours: a cancel must still be read then. */
  const sentOrWaiting = (): Promise<void> => Promise.race([sending, engineWait.promise]);

  const deliver = (text: string) => {
    outgoing.push(text);
    if (isInRunEnd || isTurnStopped) return;
    const delivery = isRunActive ? "steer" : "send";
    if (isRunActive) handOver.steered();
    isRunActive = true;
    sending = sending.then(() => send(delivery));
  };
  /** A message of the factory to the coder: in the log as Pi records it, and to the coder unless it waits for its next run. */
  const tell = (message: FactoryMessage, isDelivered: boolean) => {
    log.append({ type: "custom_message", ...message });
    if (isDelivered) deliver(message.content);
  };
  const deps: OpsDeps = {
    session: taskSession,
    cwd: workspace,
    appendEntry: (customType, data) => {
      log.append({ type: "custom", customType, data });
      signalTaskChanged(input.taskId);
      // An ask an aborted run left open is not the new round's.
      if (customType === "factory-round") commitAsk = undefined;
    },
    sendUserMessage: deliver,
    sendMessage: (message, { triggerTurn }) => tell(message, triggerTurn),
    setStatus: () => {},
    isIdle: () => !isRunActive,
    abort: () => void interrupt(),
    // The model goes with the thread's start: a model the harness lacks fails it.
    setModel: async () => true,
    hasPendingMessages: () => outgoing.length > 0,
    sessionId: () => session.id,
    contextSession: () => session,
    taskRecord: () => readTask(input.taskId),
    wave: input.wave,
    retitle: input.retitle,
  };
  recordTimeoutsIn((timeout) => record(deps, "factory-timeout", timeout));
  const handOver = createCoderHandOver({ ...deps, logEntries: () => sessionEntries(log.path), hasTool: (name) => handOverTools.includes(name) });
  const openTurn = () => handOver.open({ isStopped: stoppedRound === taskSession.snapshot!.round, isAskedForCommit: commitAsk !== undefined });

  let follower: Promise<ThreadFollower> | undefined;
  const followerOf = (followed: SessionId, isNewThread: boolean): Promise<ThreadFollower> => {
    const agent = { session: session.id, role: input.role, plan: taskRecord.plan };
    follower ??= input.measurement.follow(followed).then(() => ThreadFollower.follow(engine, followed, { agent, isNewThread, onEvent: input.onEvent }));
    return follower;
  };

  /** A step or run end that failed must not pass silently: no run follows, so a running task blocks. */
  const blockOnError = (boundary: string, error: unknown) => {
    console.error(`runner: the ${boundary} of the coder's run: ${errorText(error)}`);
    const current = taskSession.snapshot;
    if (current?.state === "running") endState(deps, current, "blocked", isEngineLoss(error) ? engineReason(errorText(error)) : `pipeline_error: ${errorText(error)}`);
  };

  const hooks: RunHooks = {
    beforeTool: { alsoTools: ["read", ASK_TOOL, MESSAGE_TOOL], decide: decideToolCall },
    afterStep: async (step) => {
      try {
        return await stepEnded(step);
      } catch (error) {
        blockOnError("step", error);
        return stopTurn(step.session).catch((takeBackError: unknown): StepDecision => {
          console.error(`runner: taking back the coder's pending messages: ${errorText(takeBackError)}`);
          return { action: "stop" };
        });
      }
    },
    onRunEnd: async (run) => {
      isInRunEnd = true;
      const steps = Promise.withResolvers<void>();
      runEnd = steps.promise;
      let decision = RUN_DONE;
      try {
        decision = await runEnded(run);
      } catch (error) {
        blockOnError("end", error);
      } finally {
        isInRunEnd = false;
        isRunActive = decision.action === "continue";
        if (isRunActive) handOver.goesOn();
        steps.resolve();
      }
      return decision;
    },
    onFollowLost: (error) => {
      if (!isRunActive) return;
      isRunActive = false;
      // No run end follows that would reset it, and a later message must start a run.
      isTurnStopped = false;
      const current = taskSession.snapshot;
      if (current !== undefined && taskSession.runner.cancelled) settleRun(deps, current, undefined, true);
      else blockOnError("run", error);
    },
  };

  async function decideToolCall(call: ToolCallRequest): Promise<ToolDecision> {
    const current = taskSession.snapshot;
    // In a running round past its output stop every tool call but the hand-over is refused.
    if (current?.state === "running" && stoppedRound === current.round) {
      return bareToolName(call.name) === CODER_DONE.name ? { allow: true } : { allow: false, reason: outputStopRefusal(hasCoderDone()) };
    }
    if (isMessageTool(bareToolName(call.name))) messageCalls.set(call.callId, call.input);
    // A write by bash passes, as on Pi: the round's check of the main checkout catches it.
    const writeRefusal = worktreeRefusal(call.name, call.input, workspace);
    if (writeRefusal !== null) return { allow: false, reason: writeRefusal };
    if (call.name === ASK_TOOL) {
      const askRefusal = await askTurnRefusalOf(call);
      if (askRefusal !== null) return { allow: false, reason: `factory_ask_supervisor: ${askRefusal}` };
    }
    return rangedReadDecision(call);
  }

  async function askTurnRefusalOf(call: ToolCallRequest): Promise<string | null> {
    // As on Pi, a call a tool made counts as the call of the message that runs that tool.
    const messageCallId = call.parentCallId ?? call.callId;
    const request = (await modelRequests(engine, call.session)).find(({ callIds }) => callIds.includes(messageCallId));
    if (request === undefined) throw new Error(`no model request made the call ${messageCallId}`);
    const hasPendingMessages = outgoing.length > 0 || (await engine.pendingMessages(call.session)).length > 0;
    return askTurnRefusal(request.callIds.length, hasPendingMessages);
  }

  /**
   * The entries the output limits count at a boundary of the run `turn`, with the answer that just ended: `calls` its
   * tool calls, `runOutputTokens` the run's output so far.
   */
  async function runEntries(turn: TurnId, runOutputTokens: number, calls: RunStep["calls"]): Promise<SessionEntry[]> {
    if (activeRun?.turn !== turn) {
      const finished = (await agentSessionEntries(session)).filter((entry) => entry.turn !== turn);
      activeRun = { turn, entries: finished as SessionEntry[], countedTokens: 0 };
    }
    activeRun.entries.push(stepEntry(calls.map(countedCall), runOutputTokens - activeRun.countedTokens));
    activeRun.countedTokens = runOutputTokens;
    return activeRun.entries;
  }

  /** A call as the output limits count it: one of the pool tool with its input, as only an ask is a report. */
  function countedCall({ callId, name }: RunStep["calls"][number]): Parameters<typeof stepEntry>[0][number] {
    const input = messageCalls.get(callId);
    return input === undefined ? bareToolName(name) : { name: MESSAGE_TOOL_NAME, arguments: input };
  }

  /**
   * What the coder reads at a boundary of its running round, logged and counted in `entries`: a sync of its worktree,
   * its output limit's report or stop. Null: nothing.
   */
  async function boundaryNotice(current: Snapshot, entries: SessionEntry[], goesOn: boolean): Promise<string | null> {
    const drafts = await boundaryDrafts(entries, current.task.settings, { goesOn, hasHandOverTool: hasCoderDone() }, () => syncOf(current));
    for (const draft of drafts) {
      tell(draft, false);
      entries.push(draft);
    }
    if (isOutputStopped(entries)) {
      stoppedRound = current.round;
      await openTurn();
    }
    return drafts.length === 0 ? null : drafts.map((draft) => draft.content).join("\n\n");
  }

  /** Syncs the running round's worktree; the message the coder must read of it, if any. */
  async function syncOf(current: Snapshot): Promise<ReturnType<typeof syncDraft> | undefined> {
    const notice = await boundarySync(taskSession.runner.run, workspace, current.task, taskRecord, input.syncRecords, current.conflictRounds > 0);
    return notice === null ? undefined : syncDraft(notice);
  }

  async function stepEnded(step: RunStep): Promise<StepDecision> {
    const calledTools = step.calls.map(({ name }) => bareToolName(name));
    handOver.stepEnded(calledTools);
    // The question ends the turn; the run end records it.
    if (await hasUndrainedAsk(session)) return stopOnQuestion(step.session);
    const current = taskSession.snapshot;
    if (current?.state !== "running") return { action: "continue" };
    // Past its output stop the coder was to hand over, nothing else.
    if (stoppedRound === current.round) {
      const isCorrecting = calledTools.includes(CODER_DONE.name) && (await handOver.mayCorrect());
      return isCorrecting ? { action: "continue" } : stopTurn(step.session);
    }
    const hasMessaged = calledTools.some(isMessageTool);
    if ((hasMessaged || isPauseDue) && (await hasPausingQuestion())) return stopOnQuestion(step.session);
    const notice = await boundaryNotice(current, await runEntries(step.turn, step.run.outputTokens, step.calls), true);
    if (notice === null) return { action: "continue" };
    handOver.goesOn();
    return { action: "continue", message: notice };
  }

  /** Without the pools the coder goes on: the run end asks them again. */
  async function hasPausingQuestion(): Promise<boolean> {
    try {
      return (await inbox.pausingQuestion()) !== null;
    } catch (error) {
      console.error(`runner: looking for the coder's open question: ${errorText(error)}`);
      return false;
    }
  }

  function stopOnQuestion(stopped: SessionId): Promise<StepDecision> {
    isStoppedOnQuestion = true;
    return stopTurn(stopped);
  }

  async function stopTurn(stopped: SessionId): Promise<StepDecision> {
    isTurnStopped = true;
    await takeBackSteered(stopped);
    return { action: "stop" };
  }

  /** Puts the messages the ended turn did not read back before the outgoing ones. */
  async function takeBackSteered(ended: SessionId): Promise<void> {
    // A steer on its way is pending only once it arrived.
    await sending;
    outgoing.unshift(...(await takeBackPending(engine, ended)));
  }

  /** The outgoing texts, with the changed contracts' follow-ups; the turn they belong to is open. */
  const nextMessage = async (): Promise<string> => {
    await openTurn();
    const notes = await input.contractNotes();
    return [...outgoing.splice(0), ...(notes === null ? [] : [notes])].join("\n\n");
  };
  /** Sends the outgoing texts: the thread's start, a new run, or steered into the active run. A failed send blocks a running task. */
  async function send(delivery: "send" | "steer"): Promise<void> {
    // An earlier send took these texts along, or the turn they were to steer is ending.
    if (outgoing.length === 0 || (delivery === "steer" && (isTurnStopped || isStartCancelled()))) return;
    // Before a new run, as Pi's `before_agent_start`: the coder reads a sync with the message that starts it.
    const current = taskSession.snapshot;
    // A stopped coder may only hand over: no conflict to resolve is put before it.
    if (delivery === "send" && current?.state === "running" && stoppedRound !== current.round) {
      const synced = await syncOf(current);
      if (synced !== undefined) {
        tell(synced, false);
        outgoing.push(synced.content);
      }
    }
    try {
      const message = await nextMessage();
      if (thread === null) {
        thread = await startCoderThread(message);
        if (thread === null) endCancelledStart(message);
      } else await engine.send(thread, { message: [{ type: "text", text: message }], delivery });
    } catch (error) {
      console.error(`runner: the coder's thread took no message: ${errorText(error)}`);
      const current = taskSession.snapshot;
      if (current?.state === "running") endState(deps, current, "blocked", isEngineLoss(error) ? engineReason(errorText(error)) : `agent_error: ${errorText(error)}`);
      isRunActive = false;
    }
  }

  /** Whether a steered text waited for a start that was cancelled: it must not start the thread after all. */
  function isStartCancelled(): boolean {
    return thread === null && (isStopping() || taskSession.snapshot?.state === "cancelled");
  }

  /** Rests the task whose thread never started; `message` goes with its next run. */
  function endCancelledStart(message: string): void {
    outgoing.unshift(message);
    settleRun(deps, taskSession.snapshot!, undefined, true);
    isRunActive = false;
  }

  /** The new thread; null: a cancel or stop ended its wait for a newer engine service. */
  async function startCoderThread(message: string): Promise<SessionId | null> {
    const roleFile = loadThreadRole(input.role);
    const files = await taskFiles(deps, taskSession.snapshot!.task);
    const systemPrompt = [input.systemPrompt, files.prompts.coder ?? "", await worktreeSection(workspace)].filter((text) => text !== "").join("\n\n");
    const restated = hasRunBefore ? [(await coderFirstMessage(taskSession.snapshot!.task, workspace)).text] : [];
    const run = await startThread(engine, {
      roleFile,
      agentRole: input.role,
      agent: input.agent,
      systemPrompt,
      message: [...restated, message].join("\n\n"),
      title: `${input.role}:${input.taskId}`,
      session,
      record: threadRecord,
      hooks,
      onEngineWait: (reason) => {
        console.error(`runner: the coder waits to start: ${reason}`);
        engineWait.resolve();
      },
      cancelled: isStopping,
    }).finally(() => (engineWait = Promise.withResolvers<void>()));
    if (run === null) return null;
    await followerOf(run.session.id, true);
    return run.session.id;
  }

  async function runEnded(run: RunEnd): Promise<RunEndDecision> {
    const wasTurnStopped = isTurnStopped;
    const wasStoppedOnQuestion = isStoppedOnQuestion;
    isTurnStopped = false;
    isStoppedOnQuestion = false;
    isPauseDue = false;
    messageCalls.clear();
    // A new thread's first run may end before its start returned.
    const events = await (await followerOf(run.session, true)).endRun(run.turn, run.result);
    input.measurement.read();
    const current = taskSession.snapshot;
    if (current === undefined) return RUN_DONE;
    await handOver.record();
    if (current.state === "running" && run.result.status !== "interrupted" && !isStopping()) {
      const pause = await pauseOnQuestion(run.session);
      if (pause !== null) return pause;
      const given = await inbox.fetch(() => false);
      const isAnswered = wasStoppedOnQuestion || given.some(({ kind }) => kind === "answer" || kind === "returned");
      const canGoOn = run.result.status === "completed" && stoppedRound !== current.round && !isStopping();
      if (isAnswered && canGoOn && outgoing.length > 0) {
        handOver.closeTurn();
        return { action: "continue", message: await nextMessage() };
      }
    }
    // All that was missing of it is the short reply after the hand-over.
    const isBrokenOffWhenDone = run.result.status === "failed" && (await handOver.isHandedOver());
    const carry = current.state === "running" && !isStopping() && !isBrokenOffWhenDone ? await carryOn(current, run, events) : null;
    if (carry === "continue") return { action: "continue", message: await nextMessage() };
    const isAborted = run.result.status === "interrupted" || carry === "cancelled";
    let ended: State | undefined;
    if (current.state === "running" && !isAborted) {
      const failureReason = run.result.status !== "failed" || isBrokenOffWhenDone ? null : isEngineLoss(run.result) ? engineReason(run.result.message) : "agent_error";
      const stopReason = stoppedRound === current.round ? OUTPUT_LIMIT_REASON : failureReason;
      const asked = commitAsk;
      const isAskOutdated = asked !== undefined && stopReason === null && (await hasChangedSince(deps, asked));
      // A message that waits gets a round of its own, which hands over for itself.
      const handOverAsk = failureReason === null ? await handOver.finish({ mayAsk: outgoing.length === 0 && !isAskOutdated }) : null;
      if (handOverAsk !== null) {
        tell({ customType: HAND_OVER_ASK_TYPE, content: handOverAsk, display: true }, false);
        outgoing.push(handOverAsk);
        return { action: "continue", message: await nextMessage() };
      }
      let { result, commitAsk: nextAsk } = await endRound(deps, current, { stopReason, commitMessage: await handOver.commitMessage() }, asked);
      if (nextAsk !== undefined) ({ result, commitAsk: nextAsk } = await askOutside(result, nextAsk));
      commitAsk = nextAsk;
      if (!result.continue) await fetchLateMessages();
      const isRoundDue = !result.continue && outgoing.length > 0 && !isStopping();
      if (isRoundDue) result = { entries: [...result.entries, ...messageRoundDrafts(taskSession.snapshot!.round)], continue: true };
      recordRoundDrafts(result.entries);
      if (result.continue) return { action: "continue", message: await nextMessage() };
      ended = taskSession.snapshot?.state;
    }
    const settling = taskSession.snapshot ?? current;
    // Read before `settleRun`, which forgets a cancel.
    const isCancelled = isStopping();
    if (settleRun(deps, settling, ended, isAborted)) await finishMerge(deps, settling);
    if (isCancelled || isAborted) return RUN_DONE;
    if (wasTurnStopped) return runWaitingMessages();
    return outgoing.length > 0 ? { action: "continue", message: await nextMessage() } : RUN_DONE;
  }

  /**
   * Asks for the commit message of the `passed` round outside the conversation. Answers the round as it goes on: ended with
   * the message, or with the ask as a turn of the conversation. A message that came meanwhile joins that turn, so it
   * reaches the coder before the merge and a change made there gets its round.
   */
  async function askOutside(passed: RoundResult, ask: CommitAsk): ReturnType<typeof endRound> {
    let refusal: string | null = null;
    if (outgoing.length === 0) {
      commitAsk = ask;
      await openTurn();
      refusal = await handOver.takeOutside(await askThreadFor(engine, session, COMMIT_MESSAGE, COMMIT_MESSAGE_QUESTION, console.error));
      await fetchLateMessages();
    }
    const current = taskSession.snapshot!;
    const hasTool = handOverTools.includes(COMMIT_MESSAGE.name);
    const entriesWithoutAsk = passed.entries.filter((draft) => draft.customType !== COMMIT_ASK_TYPE);
    if (outgoing.length > 0) {
      // A message given already is dropped: the coder may still change what it is about.
      handOver.closeTurn();
      if (hasTool) return { result: passed, commitAsk: ask };
      return { result: { entries: [...entriesWithoutAsk, ...messageRoundDrafts(current.round)], continue: true } };
    }
    const commitMessage = await handOver.commitMessage();
    if (commitMessage === null && hasTool) return { result: refusal === null ? passed : withRefusal(passed, refusal), commitAsk: ask };
    await handOver.finish({ mayAsk: false });
    recordRoundDrafts(entriesWithoutAsk);
    return endRound(deps, current, { stopReason: null, commitMessage }, ask);
  }

  /** `passed` with an ask that also says why the message given outside the conversation was refused. */
  function withRefusal(passed: RoundResult, refusal: string): RoundResult {
    const entries = passed.entries.map((draft) =>
      draft.customType === COMMIT_ASK_TYPE ? { ...draft, content: `${draft.content}\n\nThe message you gave outside this conversation was ${refusal}` } : draft,
    );
    return { ...passed, entries };
  }

  /**
   * Fetches what was stored while the round's steps ran, before the task leaves its round: at the merge it is too late, and
   * a wave's done task takes none. Without the pools the task goes on, a later fetch finds the messages.
   */
  async function fetchLateMessages(): Promise<void> {
    try {
      await inbox.fetch(() => false);
    } catch (error) {
      console.error(`runner: fetching the coder's messages before the round ends: ${errorText(error)}`);
    }
  }

  /** The run that follows a stopped turn for the messages that waited, reopening the task its run end rested. */
  async function runWaitingMessages(): Promise<RunEndDecision> {
    const current = taskSession.snapshot;
    if (current === undefined || outgoing.length === 0 || isStopping()) return RUN_DONE;
    if (isResting(current.state) && (await openFor(current, outgoing.join("\n\n"))) !== null) return RUN_DONE;
    return { action: "continue", message: await nextMessage() };
  }

  /**
   * What carries the running round's run on before its steps, its message queued: a rerun after a rate limit, or what
   * the coder reads at this boundary. "cancelled": a cancel or stop ended the rerun's wait. Null: nothing does.
   */
  async function carryOn(current: Snapshot, run: RunEnd, events: PiEvent[]): Promise<"continue" | "cancelled" | null> {
    const rateLimit = rateLimitError(events);
    if (rateLimit === null) rateLimitRetriesUsed = 0;
    const wait = rateLimit === null ? null : await rateLimitWait(input.agent.model, rateLimitRetriesUsed);
    if (wait !== null) {
      rateLimitRetriesUsed = wait.retriesUsed;
      console.error(`runner: the coder hit a rate limit (${rateLimit}): ${wait.text}`);
      endState(deps, current, "running", `${RATE_LIMIT_WAIT_REASON} until ${timeText(wait.until)}`);
      const isLongWait = wait.isForReset && wait.until.getTime() - Date.now() >= MIN_WAIT_WITHOUT_SLOT_MS;
      const sleep = () => waitForQuota(wait, input.agent.model, isStopping);
      const message = isLongWait ? await sleepWithoutSlot(sleep) : (await sleep()) ? RATE_LIMIT_RERUN_MESSAGE : null;
      if (message === null) return "cancelled";
      endState(deps, current, "running", "rate_limit");
      deliver(message);
      return "continue";
    }
    if (run.result.status !== "completed") return null;
    const entries = await runEntries(run.turn, run.result.usage?.outputTokens ?? 0, []);
    const notice = await boundaryNotice(current, entries, false);
    if (notice === null) return null;
    outgoing.push(notice);
    return "continue";
  }

  /** `sleep` with the pi-slot given up; answers what the coder is told as it goes on, null when it was cancelled. */
  async function sleepWithoutSlot(sleep: () => Promise<boolean>): Promise<string | null> {
    const resumed = await input.waitWithoutSlot(sleep, isStopping);
    if (resumed === null || isStopping()) return null;
    if (!resumed.wasGivenUp) return RATE_LIMIT_RERUN_MESSAGE;
    await enterSlot(resumed.slotDir);
    return `${RATE_LIMIT_RERUN_MESSAGE} ${SLOT_GIVEN_UP_NOTICE}`;
  }

  /** The round's entries in the log; its feedback and commit message ask go to the coder. */
  function recordRoundDrafts(drafts: readonly Draft[]): void {
    for (const draft of drafts) {
      if (draft.type === "custom") record(deps, draft.customType, draft.data);
      else tell(draft, true);
    }
  }

  /**
   * Pauses the running task on the coder's oldest open question without a default, after one more run when a factory
   * word waits for the coder. Null: it has no such question, or the task was cancelled or stopped meanwhile.
   */
  async function pauseOnQuestion(ended: SessionId): Promise<RunEndDecision | null> {
    await inbox.takeOverOutbox(session, recordLeftNote);
    const question = await inbox.pausingQuestion();
    if (question === null) return null;
    // The engine would start a turn with a message still pending.
    await takeBackSteered(ended);
    if (isStopping()) return null;
    if (outgoing.some((text) => !poolTexts.has(text))) {
      isPauseDue = true;
      const message = await nextMessage();
      return isStopping() ? null : { action: "continue", message };
    }
    const current = taskSession.snapshot;
    if (current?.state !== "running") return null;
    askSupervisor(deps, current, question.text, messageData(question).ask, question.id);
    handOver.closeTurn();
    return RUN_DONE;
  }

  function recordLeftNote(note: NoteData): void {
    const isRecorded = taskSession.snapshot?.notes?.some(({ kind, point, text }) => kind === note.kind && point === note.point && text === note.text);
    if (!isRecorded) record(deps, "factory-note", note);
  }

  async function interrupt(): Promise<void> {
    // A start on its way ends as cancelled, or leaves a run to interrupt.
    if (thread === null) await sending;
    if (thread === null || !isRunActive) return;
    await engine.interrupt(thread).catch((error: unknown) => console.error(`runner: interrupting the coder's thread: ${errorText(error)}`));
  }

  async function stop(): Promise<void> {
    // Any other stop leaves the task as it is: the next runner finds it interrupted.
    const isCancel = isCancelRequested(input.taskId);
    if (isCancel) taskSession.runner.cancel();
    await interrupt();
    if (isCancel) await Promise.all([runEnd, taskSession.merge]);
  }

  /** A message for the coder, as the factory Pi extension's `input` and `before_agent_start` take it. */
  async function message(text: string): Promise<OpResult> {
    const atRest = taskSession.snapshot;
    if (atRest === undefined) return { ok: false, error: "this session holds no task" };
    const refusal = await openFor(atRest, text);
    if (refusal !== null) return { ok: false, error: refusal };
    record(deps, "factory-message", { text });
    deliver(text);
    return { ok: true };
  }

  /** Moves the task `atRest` as a message `text` to it does; why it takes none, null when it does. */
  async function openFor(atRest: Snapshot, text: string): Promise<string | null> {
    const route = await routeMessage(deps, atRest, async () => (await input.wave())?.id ?? null);
    if (route.kind === "merging") return `the task ${MERGING_REFUSAL}`;
    if (route.kind === "done") {
      // Only a wave's task refuses a done message.
      await input.noteUndelivered((await input.wave())!.id, text);
      return `this task ${DONE_REFUSAL}`;
    }
    if (route.kind === "blocked") return `the message starts no run: ${route.reason}`;
    if (route.kind === "answer") {
      resumeAnswered(deps, atRest);
      if (atRest.at !== null) await recordAnswerWait(taskRecord, atRest.at);
    }
    if (route.kind === "opens") {
      const { opening } = route;
      startRun(deps, atRest, "message", opening);
      // The message and the conflict both reach the coder in this run.
      if (opening.conflict !== undefined) deps.sendMessage(conflictMessage(atRest.round, opening.conflict), { triggerTurn: true });
    }
    return null;
  }

  /** Takes the task at rest up for the messages of its pool; false: no run opened, which its log or the runner's says. */
  async function takeUp(): Promise<boolean> {
    try {
      const refusal = await openFor(taskSession.snapshot!, "");
      if (refusal !== null) console.error(`runner: ${refusal}`);
      return refusal === null;
    } catch (error) {
      console.error(`runner: taking the task up for its messages: ${errorText(error)}`);
      return false;
    }
  }

  let readItemCount = 0;
  let readTexts = "";
  /** The texts of the thread's user messages, of which each call reads the new ones. */
  async function conversation(): Promise<string> {
    if (thread === null) return "";
    const items = await transcriptItems(engine, thread, readItemCount);
    readItemCount += items.length;
    const texts = items.flatMap((item) => (item.type === "user" ? item.content.flatMap((part) => (part.type === "text" ? [part.text] : [])) : []));
    readTexts += texts.join("\n");
    return readTexts;
  }

  const logEntries = await sessionEntries(log.path);
  taskSession.snapshot = rebuild(logEntries);
  for (const { customType, data } of logEntries) {
    const { text, message: poolMessage } = (data ?? {}) as { text?: string; message?: string };
    if (customType === "factory-message" && text !== undefined && poolMessage !== undefined) poolTexts.add(text);
  }
  if (taskSession.snapshot && isOutputStopped(logEntries as SessionEntry[])) stoppedRound = taskSession.snapshot.round;
  const attached = await attachedThread(engine, session, hooks);
  thread = attached.thread;
  outgoing.push(...attached.unsent);
  const deliverPoolMessage = (text: string) => {
    poolTexts.add(text);
    deliver(text);
  };
  const inbox = openCoderInbox(
    { task: taskRecord, seat: input.seat, snapshot: () => taskSession.snapshot, takeUp, record: (entry) => record(deps, "factory-message", entry), deliver: deliverPoolMessage, conversation },
    attached.unsent,
  );
  if (thread !== null) {
    const startedWith = await readThreadRecord(thread);
    handOverTools = handOverTools.filter((name) => threadContract(startedWith, name) !== undefined);
    await writeThreadRecord(thread, threadRecord);
    // Before a run is resumed: all that comes after is news.
    await followerOf(thread, false);
  }
  // Accepted right before a runner died: it belongs to the round the task is found in.
  await handOver.record();
  // A run is active only inside the runner that started it: a task found in a state that does not rest was interrupted.
  if (taskSession.snapshot && !isResting(taskSession.snapshot.state)) await resumeTask(deps, taskSession.snapshot);

  return {
    async command(text) {
      const trimmed = text.trimStart();
      if (trimmed.trimEnd() === MESSAGES_COMMAND) return { ok: true };
      const result = trimmed.startsWith(FACTORY_COMMAND)
        ? await runTaskVerb(deps, trimmed.slice(FACTORY_COMMAND.length)).catch((error): OpResult => ({ ok: false, error: errorText(error) }))
        : trimmed.startsWith("/")
          ? { ok: false as const, error: `a thread coder runs no command ${trimmed.split(/\s/, 1)[0]}` }
          : await message(text);
      await sentOrWaiting();
      return result;
    },
    async fetchMessages(mayTakeUp) {
      await inbox.fetch(() => mayTakeUp && !isRunActive && !isInRunEnd);
      await sentOrWaiting();
    },
    takeOverMessage: (message) => inbox.takeOverMessage(message),
    isRunActive: () => isRunActive || isInRunEnd,
    stop,
    close: async () => (await follower)?.close(),
  };
}

/**
 * The session's thread, idle and with `hooks` attached, and the messages still pending on it; no thread when it has none
 * or the engine deleted it (a new one starts).
 */
async function attachedThread(engine: Engine, session: AgentSession, hooks: RunHooks): Promise<{ thread: SessionId | null; unsent: string[] }> {
  const thread = await sessionThread(session);
  if (thread === null) return { thread, unsent: [] };
  try {
    // A turn a lost runner left running ends before the hooks are attached: its waiting step is offered to no one.
    const unsent = await endLeftRun(engine, thread);
    await attachAsCreated(engine, thread, hooks);
    return { thread, unsent };
  } catch (error) {
    // The new thread is recorded after it: the last one is the one to resume.
    if (!(error instanceof EngineError && error.code === "not_found")) throw error;
    return { thread: null, unsent: [] };
  }
}

/**
 * Ends the task `cancelled` in its log, or `done` when its merge landed (`cancelLeftTask`), then the turn a dead runner left
 * on its thread. The caller holds the task's lock and no runner of it lives.
 */
export async function cancelWithoutRunner(taskRecord: TaskRecord): Promise<void> {
  const { id, repo, branch, sessionDir, sessionId, wave, plan } = taskRecord;
  const session: AgentSession = { dir: sessionDir, id: sessionId };
  const log = await openTaskLog(session, repo);
  const deps: RecordingDeps = {
    session: { ...newTaskSession(), snapshot: rebuild(await sessionEntries(log.path)) },
    cwd: repo,
    workRef: `refs/heads/${branch}`,
    appendEntry: (customType, data) => {
      log.append({ type: "custom", customType, data });
      signalTaskChanged(id);
    },
    taskRecord: async () => taskRecord,
    // Nothing merges here: only whether the task has a wave counts.
    wave: async () => (wave === null ? null : { id: wave, mergeRefusal: null, testFiles: [], key: null, plan, pointIds: [], rejectedFindingIds: [] }),
  };
  await cancelLeftTask(deps, taskRecord);
  await endLeftTurn(session);
}

/** Ends the turn left on the session's thread, as far as the engine answers within `LEFT_TURN_LIMIT_MS`. */
async function endLeftTurn(session: AgentSession): Promise<void> {
  const thread = await sessionThread(session);
  if (thread === null) return;
  const endTurn = async () => {
    const engine = await viewEngine();
    if (engine !== null) await endLeftRun(engine, thread);
  };
  // Unreferenced: the limit must not keep a finished action's process alive.
  const limit = new Promise<void>((resolve) => void setTimeout(resolve, LEFT_TURN_LIMIT_MS).unref());
  await Promise.race([endTurn().catch((error: unknown) => console.error(`factory: ending the turn left on thread ${thread}: ${errorText(error)}`)), limit]);
}

/** The task log: the session file with Pi's header (cwd: the workspace), created when missing; entries chained by id as Pi's. */
async function openTaskLog(session: AgentSession, workspace: string): Promise<{ path: string; append(entry: Record<string, unknown>): void }> {
  let path = await sessionFile(session);
  if (path === null) {
    const now = new Date().toISOString();
    path = join(session.dir, `${now.replace(/[:.]/g, "-")}_${session.id}.jsonl`);
    await mkdir(session.dir, { recursive: true });
    await writeFile(path, `${JSON.stringify({ type: "session", version: 3, id: session.id, timestamp: now, cwd: workspace })}\n`);
  }
  let parentId = jsonLines<{ id?: string }>(await readFile(path, "utf8")).at(-1)?.id ?? null;
  const logPath = path;
  return {
    path,
    append(entry) {
      // Synchronous: an entry is in the file before the next one, and before any reader is told.
      const id = crypto.randomUUID().slice(0, 8);
      appendFileSync(logPath, `${JSON.stringify({ ...entry, id, parentId, timestamp: new Date().toISOString() })}\n`);
      parentId = id;
    },
  };
}

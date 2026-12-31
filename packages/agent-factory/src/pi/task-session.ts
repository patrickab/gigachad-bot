/**
 * A factory task's own session (`pi/index.ts` chooses it): the pipeline of the task, run inside its Pi session, its
 * tools and the `/factory` task verbs. All of its state is this session's: none is shared with the supervisor's kind.
 * - After every coder turn (`agent_before_settle`): gates, protected paths, review. The merge starts in `agent_settled`,
 *   the first place that knows whether the run was aborted; it is not awaited there: Pi defers every prompt,
 *   `/factory cancel` included, until those handlers return
 * - What a message does by the task's state is `routeMessage`'s (`task/ops.ts`): `input` takes its route and refuses
 *   with a notification, `before_agent_start` applies it to the user message's run; one a done wave task refuses also
 *   becomes a note of the wave
 * - The verbs, the round's end and the rest after a run are `task/ops.ts`'s, shared with thread coders
 *   (`task/thread-task.ts`)
 * - The task's record is read by the id in the Pi's assignment; only a user's own Pi, which has none, finds it by session
 * - Every `factory-*` entry signals the task's change (`signalTaskChanged`) once it can be read in the session file: at
 *   once for `pi.appendEntry`, at the next `agent_start` or `agent_settled` for the entries `agent_before_settle` and
 *   `turn_end` return, as Pi writes those only after the handler
 * - The task's lock: a run starts only while this Pi holds it (`holdTask`), through running, merging and a pause; any other
 *   rest and the session's end release it. So no runner works the task beside it, and whoever has a message for the coder
 *   signals it. A Pi with an assignment is its runner's, which holds the lock. A task without a record has no lock. A
 *   session whose task went on in another process since it was opened takes no lock: its state is old
 * - Pi may refuse a message after its `input` handlers ran and tells nobody: a run that does not start within
 *   `RUN_START_LIMIT_MS` gives the task back (`giveUpMissingRun`)
 * - The coder's pool (`task/coder-inbox.ts`, shared with thread coders) is used only while the task is held. Its messages
 *   are entries this session adds at a step's end, at the run's end or as the start of a run, never Pi's queue, which
 *   gives nothing back when a question pauses the task
 * - A question that pauses the task (`factory_message`, no default) ends the run by the tool's `terminate`. Pi goes on
 *   when the same answer called other tools too: the next step's calls are refused then while the question is open. The
 *   run's end records the pause, or goes on with the answer that is there by then
 * - An answer typed here goes into the pool as the owner's, so the question is closed, and starts the run in the pool's words
 * - A task without a record is in no pool: its ask pauses it all the same, and a typed message answers it
 * - What a changed contract left on the task's record is told at a run's start and when a run's end goes on
 * - `report_finding`'s categories are resolved as a launch does, when the session's tools are registered. Where they
 *   cannot be read, `/factory start` fails; a session that already holds a task warns and gets a factory agent's defaults
 * - `factory.yaml` and the role prompts come from the task's base commit, never from the tree the coder edits
 * - The coder's scouts (`spawn-subagent-tool.ts`) are owed to it: its turn end waits for their reports
 * - Output limits (`task/output-limits.ts`, `boundaryDrafts` shared with thread coders), read from the branch: a turn
 *   end tells the agent to report or stop; after
 *   the stop every tool call but `coder_done` is refused and terminates the run, and the round ends `blocked` without its pipeline.
 *   A `coder_done` refused up to its limit ends the run too, `blocked` with the output limit
 * - The coder hands over with `coder_done`, which also gives the message of the task's commit (`task/coder-hand-over.ts`,
 *   shared with thread coders), registered here, as this Pi has no factory tool server: its turn is opened at a run's start, at the stop and as a run's end goes on; the accepted call
 *   is logged at the run's end, and once the task is held for one a dead process left
 * - The task worktree: a system prompt section names it and the main checkout, and a file-writing tool (`write`,
 *   `edit`, `hashline_edit`) is refused a path that resolves outside it (`task/worktree-sync.ts`, shared with thread
 *   coders). Reads go anywhere; `bash` is not guarded, the round's check of the main checkout (`task/pipeline.ts`) is
 *   what catches a change made there
 * - The section names the session folder `ctx.cwd` unresolved, never its pi-slot: a slot path in the system prompt
 *   would make a resume in another slot rewrite the session file (`base/session-move.ts`)
 * - Target sync (contract target-sync): at a running coder's `turn_end` and `before_agent_start`, never while a tool
 *   runs, its mainBranch's tip is merged into the worktree (`task/worktree-sync.ts` `boundarySync`)
 */
import { dirname } from "node:path";
import { checkWritten, CODER_DONE } from "agent-definitions/contracts";
import type {
  AgentBeforeSettleEvent,
  AgentBeforeSettleEventResult,
  AgentSettledEvent,
  BeforeAgentStartEvent,
  BeforeAgentStartEventResult,
  CustomMessageEntryDraft,
  ExtensionAPI,
  ExtensionContext,
  InputEvent,
  InputEventResult,
  ToolCallEvent,
  ToolCallEventResult,
  TurnEndEvent,
  TurnEndEventResult,
} from "@earendil-works/pi-coding-agent";
import { callPoolTool } from "../agents/message-client.ts";
import { messageData } from "../agents/messages.ts";
import { isMessageAsk, MESSAGE_TOOL_NAME } from "../agents/session-figures.ts";
import { findingCategories, type FindingCategories } from "memory-store/report-finding";
import type { DecisionAsk, State } from "../answers.ts";
import { unlockFile } from "../base/lock.ts";
import { syncRecords } from "../plan/sync-facts.ts";
import { boundarySync, syncDraft, worktreeRefusal } from "../task/worktree-sync.ts";
import { type CoderHost, type CoderInbox, openCoderInbox, recordAnswerWait } from "../task/coder-inbox.ts";
import { type CoderHandOver, createCoderHandOver, HAND_OVER_ASK_TYPE, takeCoderHandOver } from "../task/coder-hand-over.ts";
import { DONE_REFUSAL } from "../task/launch.ts";
import { boundaryDrafts, isOutputStopped, OUTPUT_LIMIT_REASON, OUTPUT_STOP_TYPE, outputStopRefusal } from "../task/output-limits.ts";
import {
  askSupervisor,
  conflictMessage,
  endRound,
  finishMerge,
  keepsChangelog,
  newTaskSession,
  record,
  resumeAnswered,
  resumeTask,
  routeMessage,
  runTaskVerb,
  settleRun,
  startRun,
  STATUS_KEY,
  taskFiles,
  worktreeSection,
  type OpResult,
  type MessageRoute,
  type OpsDeps,
} from "../task/ops.ts";
import { messageRoundDrafts } from "../task/pipeline.ts";
import { readFactoryStates } from "../task/session-inbox.ts";
import { recordTimeoutsIn } from "../base/run.ts";
import { applyEntry, isResting, messageText, rebuild, stateDraft, type EntryData, type EntryType, type Snapshot } from "../task/state.ts";
import { lockTaskInPi, readTask, sessionTask, signalTaskChanged, taskChangedPath, taskLockPath, type TaskRecord } from "../task/tasks.ts";
import { engineReason, FETCH_INTERVAL_MS, NEWS_POLL_MS } from "../task/thread-task.ts";
import { splitModelId } from "../base/models.ts";
import { errorText, fileStamp, isBusy, isRecord } from "../base/util.ts";
import { sayToStartedCoder } from "../wave/coder-delivery.ts";
import { coderSeat } from "../wave/coder-seat.ts";
import { contractCheck } from "../wave/contracts.ts";
import { noteUndelivered, retitleTask, taskRunWave } from "../wave/wave-update.ts";
import { reportAgentFinding, reportFindingTool, taskWork } from "../plan/report-finding.ts";
import { launchFindingCategories } from "../agents/thread-launch.ts";
import { taskMapContext } from "../actions/map-tools.ts";
import { registerMapTools } from "./map-tools.ts";
import { type PoolToolAnswer, registerPoolTool } from "./pool-tool.ts";
import { tellUser } from "./session-messages.ts";
import { createScoutTracker, type ScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { toolError, toolText } from "../actions/factory-call.ts";
import { AGENT_VALUE, agentValue } from "../base/agent-values.ts";

/** Tag of the system prompt section that carries `.factory/agents/coder.md`. */
const ROLE_SECTION = "factory_role";
/** Tag of the system prompt section that names the task worktree and the repository's main checkout. */
const WORKTREE_SECTION = "factory_worktree";
/** The type of the entry that brings the coder what its pool or a changed contract tells it. */
const CODER_MESSAGE_TYPE = "factory-coder-message";
/** How long a run may take to start once this Pi took the task for it; Pi may look its login up first. */
const RUN_START_LIMIT_MS = 30_000;
const PAUSE_REFUSAL = "your open question pauses the task: this call did not run, call it again once you have the answer";
const HELD_ELSEWHERE = "another process works this task: try again once it has ended";
const MOVED_ON = "the task went on outside this session: open the session again";

/** The task this Pi works: it holds the task's lock, itself or through the runner that started it. */
interface HeldTask {
  record: TaskRecord;
  inbox: CoderInbox;
  isLockOwn: boolean;
  newsTimer: ReturnType<typeof setInterval>;
}

/** A question that pauses the task; `id` absent: of a task in no pool. */
type PausingQuestion = { text: string; ask?: DecisionAsk; id?: string };

/** The record of the task in this Pi's session `sessionId`; undefined when the factory has none. */
async function ownTask(sessionId: string): Promise<TaskRecord | undefined> {
  const assignedId = agentValue(AGENT_VALUE.taskId);
  return assignedId === undefined ? sessionTask(sessionId) : readTask(assignedId);
}

/** `taskRunWave` of the task in this Pi's session `sessionId`. */
export async function sessionWave(sessionId: string): ReturnType<typeof taskRunWave> {
  const record = await ownTask(sessionId);
  return record === undefined ? null : taskRunWave(record);
}

/** The text of every message to the coder the session holds, typed or added by an extension. */
function conversationText(entries: Iterable<{ type: string }>): string {
  const texts: string[] = [];
  for (const entry of entries) {
    const { message, content } = entry as { message?: { role?: unknown; content?: unknown }; content?: unknown };
    if (entry.type === "message" && message?.role === "user") texts.push(messageText(message));
    if (entry.type === "custom_message") texts.push(messageText({ content }));
  }
  return texts.join("\n");
}

const coderMessage = (content: string): CustomMessageEntryDraft => ({ type: "custom_message", customType: CODER_MESSAGE_TYPE, content, display: true });

/** The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. */
export interface TaskSession {
  /** The coder's scouts; the factory tool and the supervisor's `spawn_subagent` tool start them through it. */
  scouts: ScoutTracker;
  /** `/factory` with a task verb: start, init, retry, cancel, reviewed. */
  command(args: string, ctx: ExtensionContext): Promise<void>;
  sessionStart(ctx: ExtensionContext): Promise<void>;
  sessionTree(ctx: ExtensionContext): void;
  shutdown(): Promise<void>;
  input(event: InputEvent, ctx: ExtensionContext): Promise<InputEventResult | undefined>;
  beforeAgentStart(event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined>;
  agentStart(ctx: ExtensionContext): void;
  turnEnd(event: TurnEndEvent, ctx: ExtensionContext): Promise<TurnEndEventResult | undefined>;
  /** Refuses a tool call while an open question is about to pause the task; asked before `toolCall`. */
  refuseBeforePause(): Promise<ToolCallEventResult | undefined>;
  toolCall(event: ToolCallEvent, ctx: ExtensionContext): ToolCallEventResult | undefined;
  beforeSettle(event: AgentBeforeSettleEvent, ctx: ExtensionContext): Promise<AgentBeforeSettleEventResult | undefined>;
  settled(event: AgentSettledEvent, ctx: ExtensionContext): Promise<void>;
}

/** The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task. */
export function createTaskSession(pi: ExtensionAPI, onTask: () => void): TaskSession {
  const session = newTaskSession();
  /** The id of the task this session resumed. */
  let resumedTaskId: string | undefined;
  const signalChanged = () => {
    const taskId = agentValue(AGENT_VALUE.taskId) ?? resumedTaskId;
    if (taskId !== undefined) signalTaskChanged(taskId);
  };
  const appendEntry = <K extends EntryType>(customType: K, data: EntryData[K]) => {
    pi.appendEntry(customType, data);
    signalChanged();
  };
  /** `agent_before_settle` or `turn_end` returned entries whose signal waits until Pi wrote them. */
  let isSignalDue = false;
  const signalReturnedEntries = () => {
    if (isSignalDue) signalChanged();
    isSignalDue = false;
  };
  // A task's Pi records the limits its steps ran into (`timedOut`) in the task's session.
  recordTimeoutsIn((timeout) => {
    if (agentValue(AGENT_VALUE.taskSession) !== "1" || !session.snapshot) return;
    appendEntry("factory-timeout", timeout);
    session.snapshot = applyEntry(session.snapshot, "factory-timeout", timeout);
  });
  const scouts = createScoutTracker({ isCoder: () => session.snapshot !== undefined, holds: () => session.snapshot?.state === "running" });
  /** The state the last `agent_before_settle` pipeline ended in, until `agent_settled` has acted on it. */
  let roundEnd: State | undefined;
  /** The route the `input` handler took for the user message whose run `before_agent_start` starts next. */
  let routed: MessageRoute | undefined;
  let held: HeldTask | null = null;
  /** The pool messages taken for the coder and not yet in the session. */
  let outgoing: string[] = [];
  let isFetchDue = false;
  /** The pool tool was called since the last step's end. */
  let hasMessaged = false;
  /** A question was open at the last step's end: the run is to end without another tool call. */
  let isPauseDue = false;
  /** A call of the running step told Pi to end the run for an open question. */
  let isRunEnding = false;
  /** The open question of a task in no pool. */
  let ownQuestion: PausingQuestion | null = null;
  /** The last failure to reach the pools the user was told of. */
  let toldFailure: string | undefined;
  let taskTools = false;
  /** The factory's record of this session's task, looked up once. */
  let taskRecord: Promise<TaskRecord | undefined> | undefined;
  const sessionRecord = (ctx: ExtensionContext): Promise<TaskRecord | undefined> => {
    taskRecord ??= ownTask(ctx.sessionManager.getSessionId()).catch(() => undefined);
    return taskRecord;
  };

  const sessionCategories = async (ctx: ExtensionContext): Promise<FindingCategories> =>
    launchFindingCategories(ctx.cwd, (await sessionRecord(ctx))?.role ?? "coder");

  const deps = (ctx: ExtensionContext): OpsDeps => ({
    session,
    cwd: ctx.cwd,
    appendEntry,
    sendUserMessage: (text) => pi.sendUserMessage(text),
    sendMessage: (message, options) => pi.sendMessage(message, options),
    setStatus: (key, text) => ctx.ui.setStatus(key, text),
    isIdle: () => ctx.isIdle(),
    abort: () => ctx.abort(),
    setModel: async (name) => {
      const { provider, model: modelName } = splitModelId(name);
      const model = provider === null ? undefined : ctx.modelRegistry.find(provider, modelName);
      if (model === undefined) return false;
      // Already on it (the runner starts Pi with `--model`): no switch, so no `model_select` that an extension could
      // persist into the worktree's `.pi/settings.json`.
      if (ctx.model?.provider === model.provider && ctx.model.id === model.id) return ctx.modelRegistry.hasConfiguredAuth(model);
      return pi.setModel(model);
    },
    hasPendingMessages: () => outgoing.length > 0 || ctx.hasPendingMessages(),
    sessionId: () => ctx.sessionManager.getSessionId(),
    contextSession: () => {
      const sessionFile = ctx.sessionManager.getSessionFile();
      if (sessionFile === undefined) throw new Error("factory: the task session has no session file to record its context beside");
      return { dir: dirname(sessionFile), id: ctx.sessionManager.getSessionId() };
    },
    taskRecord: () => ownTask(ctx.sessionManager.getSessionId()),
    wave: () => sessionWave(ctx.sessionManager.getSessionId()),
    retitle: async (title) => {
      const record = await ownTask(ctx.sessionManager.getSessionId());
      if (record !== undefined) await retitleTask(record.id, title);
    },
  });

  let handOver: CoderHandOver | undefined;
  /** The hand-overs of this session's coder. */
  const handOverOf = (ctx: ExtensionContext): CoderHandOver =>
    (handOver ??= createCoderHandOver({ ...deps(ctx), logEntries: () => ctx.sessionManager.getEntries(), coderTool: () => CODER_DONE, keepsChangelog: () => keepsChangelog(deps(ctx)) }));

  /** Merges the mainBranch's tip into a running coder's worktree; the message the coder must read of it, if any. */
  const syncedMessage = async (ctx: ExtensionContext): Promise<CustomMessageEntryDraft | undefined> => {
    const current = session.snapshot;
    if (current?.state !== "running") return;
    const content = await boundarySync(session.runner.run, ctx.cwd, current.task, await sessionRecord(ctx), syncRecords, current.conflictRounds > 0);
    return content === null ? undefined : syncDraft(content);
  };

  /** Makes this Pi the one process that works the task; why it cannot, else null. */
  const holdTask = async (ctx: ExtensionContext): Promise<string | null> => {
    if (held !== null) return null;
    const task = await sessionRecord(ctx);
    if (task === undefined) return null;
    const isLockOwn = agentValue(AGENT_VALUE.taskId) === undefined;
    if (isLockOwn) {
      try {
        await lockTaskInPi(task.id);
      } catch (error) {
        if (!isBusy(error)) throw error;
        return HELD_ELSEWHERE;
      }
      if (await hasMovedOn(task, ctx)) {
        await unlockFile(taskLockPath(task.id));
        return MOVED_ON;
      }
    }
    isFetchDue = true;
    held = { record: task, inbox: openCoderInbox(coderHost(task, ctx)), isLockOwn, newsTimer: watchNews(task.id, ctx) };
    await handOverOf(ctx).record();
    return null;
  };

  /** Whether another process wrote states of the task this session has not read. */
  const hasMovedOn = async (task: TaskRecord, ctx: ExtensionContext): Promise<boolean> => {
    const isState = (entry: { type: string; customType?: string }) => entry.type === "custom" && entry.customType === "factory-state";
    const knownCount = ctx.sessionManager.getEntries().filter(isState).length;
    return (await readFactoryStates(task.sessionDir, task.sessionId)).count > knownCount;
  };

  const releaseTask = async (): Promise<void> => {
    if (held === null) return;
    const { record: task, isLockOwn, newsTimer } = held;
    held = null;
    clearInterval(newsTimer);
    if (isLockOwn) await unlockFile(taskLockPath(task.id));
  };

  /** Leaves the task to whoever works it next, unless it runs here or waits here for an answer. */
  const releaseAtRest = async (): Promise<void> => {
    const state = session.snapshot?.state;
    const isWorkedHere = state !== undefined && (!isResting(state) || state === "waiting_answer");
    if (!isWorkedHere) await releaseTask();
  };

  const coderHost = (task: TaskRecord, ctx: ExtensionContext): CoderHost => ({
    task,
    seat: () => coderSeat(task),
    snapshot: () => session.snapshot,
    takeUp: () => takeUp(ctx),
    record: (entry) => record(deps(ctx), "factory-message", entry),
    deliver: (text) => void outgoing.push(text),
    conversation: async () => conversationText(ctx.sessionManager.getBranch()),
  });

  /** Looks for the task's signal; a paused task takes its answer at once, a running one at its next step's end. */
  const watchNews = (taskId: string, ctx: ExtensionContext): HeldTask["newsTimer"] => {
    let seenNews = fileStamp(taskChangedPath(taskId));
    let nextFetchAt = Date.now() + FETCH_INTERVAL_MS;
    let idleSince: number | null = null;
    const timer = setInterval(() => {
      const state = session.snapshot?.state;
      const isRunMissing = ctx.isIdle() && state !== "waiting_answer" && state !== "merging";
      idleSince = isRunMissing ? (idleSince ?? Date.now()) : null;
      if (idleSince !== null && Date.now() - idleSince > RUN_START_LIMIT_MS) return void giveUpMissingRun(ctx);
      const news = fileStamp(taskChangedPath(taskId));
      if (news === seenNews && Date.now() < nextFetchAt) return;
      seenNews = news;
      nextFetchAt = Date.now() + FETCH_INTERVAL_MS;
      isFetchDue = true;
      if (state === "waiting_answer") void startOnMessages(ctx);
    }, NEWS_POLL_MS);
    timer.unref();
    return timer;
  };

  /** Pi refused the message whose run the task was taken for, for want of a model or a login, and tells no extension. */
  const giveUpMissingRun = async (ctx: ExtensionContext): Promise<void> => {
    if (session.snapshot?.state === "running") settleRun(deps(ctx), session.snapshot, undefined, false);
    routed = undefined;
    await releaseTask();
  };

  /** Fetches the coder's messages into `outgoing`; pools that cannot be reached are asked again later. */
  const fetchMessages = async (ctx: ExtensionContext, mayTakeUp: () => boolean): Promise<void> => {
    if (held === null) return;
    isFetchDue = false;
    try {
      await held.inbox.fetch(mayTakeUp);
      toldFailure = undefined;
    } catch (error) {
      isFetchDue = true;
      const failure = errorText(error);
      if (failure !== toldFailure) ctx.ui.notify(`factory: ${failure}`, "warning");
      toldFailure = failure;
    }
  };

  const takeOutgoing = (): CustomMessageEntryDraft[] => outgoing.splice(0).map(coderMessage);

  /** Starts a run on the messages that take the task at rest up. */
  const startOnMessages = async (ctx: ExtensionContext): Promise<void> => {
    const isAtRest = () => !session.disposed && session.snapshot !== undefined && isResting(session.snapshot.state) && ctx.isIdle();
    if (!isAtRest()) return;
    await fetchMessages(ctx, isAtRest);
    if (session.disposed || outgoing.length === 0) return;
    const { customType, content, display } = coderMessage(outgoing.splice(0).join("\n\n"));
    pi.sendMessage({ customType, content, display }, { triggerTurn: true });
  };

  /** Resumes the paused round or opens a run on the task at rest; false: neither. */
  const takeUp = async (ctx: ExtensionContext): Promise<boolean> => {
    const ops = deps(ctx);
    const atRest = session.snapshot!;
    try {
      const route = await routeMessage(ops, atRest, async () => held?.record.wave ?? null);
      if (route.kind === "answer") await resumeOnAnswer(ctx, atRest);
      if (route.kind === "opens") {
        startRun(ops, atRest, "message", route.opening);
        if (route.opening.conflict !== undefined) ops.sendMessage(conflictMessage(atRest.round, route.opening.conflict), { triggerTurn: false });
      }
      if (route.kind === "blocked") ctx.ui.notify(`factory: the message starts no run: ${route.reason}`, "error");
      return route.kind === "answer" || route.kind === "opens";
    } catch (error) {
      ctx.ui.notify(`factory: the message starts no run: ${errorText(error)}`, "error");
      return false;
    }
  };

  const resumeOnAnswer = async (ctx: ExtensionContext, atRest: Snapshot): Promise<void> => {
    resumeAnswered(deps(ctx), atRest);
    const task = await sessionRecord(ctx);
    if (task !== undefined && atRest.at !== null) await recordAnswerWait(task, atRest.at);
  };

  /** The coder's open question that pauses the task; throws when the pools cannot be reached. */
  const pausingQuestion = async (): Promise<PausingQuestion | null> => {
    if (held === null) return ownQuestion;
    const question = await held.inbox.pausingQuestion();
    return question && { text: question.text, ask: messageData(question).ask, id: question.id };
  };

  /** `pausingQuestion` within a run: without the pools the coder goes on, the run's end asks them again. */
  const isQuestionOpen = (): Promise<boolean> => pausingQuestion().then((question) => question !== null, () => false);

  const callMessageTool = async (ctx: ExtensionContext, params: unknown, signal: AbortSignal | undefined): Promise<PoolToolAnswer> => {
    hasMessaged = true;
    const isAsk = isMessageAsk({ name: MESSAGE_TOOL_NAME, arguments: params });
    const isInNoPool = (await sessionRecord(ctx)) === undefined;
    const answer = isInNoPool ? askTheUser(isAsk, params as Record<string, unknown>) : await callPoolTool(ctx.sessionManager.getSessionId(), params, signal);
    const endsRun = isAsk && !answer.isError && session.snapshot?.state === "running" && (await isQuestionOpen());
    isRunEnding ||= endsRun;
    return { ...answer, endsRun };
  };

  /** The pool tool of a task the factory has no record of: only an ask reaches anybody, the user of this session. */
  const askTheUser = (isAsk: boolean, { message, default: fallback }: Record<string, unknown>): PoolToolAnswer => {
    if (!isAsk) return { text: "this task is in no message pool: only an `ask` reaches somebody, the user of this session", isError: true };
    if (typeof message !== "string" || message.trim() === "") return { text: "ask needs `message`, a non-empty string", isError: true };
    if (typeof fallback === "string") return { text: "Nobody answers while you work: go on with your default.", isError: false };
    ownQuestion = { text: message };
    return { text: "Question recorded: the task waits for the answer, which comes as the next message.", isError: false };
  };

  /** The answer typed into the paused session, said in the coder's pool: what the run starts with instead of it. */
  const answerInPool = async (task: TaskRecord, text: string, ctx: ExtensionContext): Promise<InputEventResult> => {
    await sayToStartedCoder(task, text, "owner");
    await fetchMessages(ctx, () => true);
    // A look at the task's signal may have started the run with it already.
    if (outgoing.length === 0) return { action: "handled" };
    return { action: "transform", text: outgoing.splice(0).join("\n\n") };
  };

  /** What changed contracts left on the task's record for the coder, null when nothing. */
  const contractNotes = async (ctx: ExtensionContext): Promise<string | null> => {
    if (held === null) return null;
    try {
      return await contractCheck(held.record.id);
    } catch (error) {
      ctx.ui.notify(`factory: looking at the task's contracts: ${errorText(error)}`, "warning");
      return null;
    }
  };

  /** Everything that waits for the coder as its run goes on. */
  const waitingDrafts = async (ctx: ExtensionContext): Promise<CustomMessageEntryDraft[]> => {
    const notes = await contractNotes(ctx);
    return [...takeOutgoing(), ...(notes === null ? [] : [coderMessage(notes)])];
  };

  /**
   * `report_finding`, `factory_message` as a coder's, `map_read` and `map_write` exist in task sessions only:
   * registered once the session holds a task.
   */
  const registerTools = (categories: FindingCategories) => {
    if (taskTools || !session.snapshot) return;
    taskTools = true;
    const findingTool = reportFindingTool(categories);
    pi.registerTool({
      ...findingTool,
      async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
        const record = await sessionRecord(ctx);
        const reporter = {
          session: ctx.sessionManager.getSessionId(),
          role: record?.role ?? "coder",
          cwd: ctx.cwd,
          categories,
          work: record === undefined ? {} : taskWork(record),
        };
        try {
          return toolText(await reportAgentFinding(params as Record<string, unknown>, reporter));
        } catch (error) {
          return toolError(`${findingTool.name}: ${errorText(error)}`);
        }
      },
    });
    registerMapTools(pi, ["map_read", "map_write"], async (ctx) => {
      const record = await sessionRecord(ctx);
      if (record === undefined) throw new Error("the map tools run only in a task's session");
      return taskMapContext(record, ctx.cwd, ctx.sessionManager.getSessionId());
    });
    registerHandOverTool();
    registerPoolTool(pi, { promptSnippet: "Ask your partner in this task a question or tell it something", call: callMessageTool });
  };

  /** Registers `coder_done`; once the round is stopped it also ends the run, unless a refused call may be corrected. */
  const registerHandOverTool = () => {
    const { name, description, schema } = CODER_DONE;
    pi.registerTool({
      name,
      label: name,
      description,
      promptSnippet: description,
      parameters: schema,
      executionMode: "sequential",
      async execute(_toolCallId, params: unknown, _signal, _onUpdate, ctx) {
        const { isAccepted, text } = await takeCoderHandOver(deps(ctx).contextSession(), params);
        const isStopped = isOutputStopped(ctx.sessionManager.getBranch());
        const endsRun = isStopped && (isAccepted || !(await handOverOf(ctx).mayCorrect()));
        const answer = isAccepted ? toolText(text) : toolError(`${name}: ${text}`);
        return { ...answer, ...(endsRun && { terminate: true }) };
      },
    });
  };

  /**
   * Counts the step's hand-over calls that Pi refused by their schema: it validates before it would run the tool.
   * Answers whether there were any.
   */
  const countSchemaRefusals = async ({ message, toolResults }: TurnEndEvent, ctx: ExtensionContext): Promise<boolean> => {
    let hasRefusals = false;
    for (const { toolCallId, toolName, isError, content } of toolResults) {
      if (toolName !== CODER_DONE.name || !isError || message.role !== "assistant") continue;
      // The tool's own refusals start with its name and are counted already.
      const isAnsweredByTool = content.some((part) => part.type === "text" && part.text.startsWith(`${toolName}: `));
      if (isAnsweredByTool) continue;
      const call = message.content.find((part) => part.type === "toolCall" && part.id === toolCallId);
      if (call?.type !== "toolCall" || checkWritten<unknown>(CODER_DONE, call.arguments).ok) continue;
      await takeCoderHandOver(deps(ctx).contextSession(), call.arguments);
      hasRefusals = true;
    }
    return hasRefusals;
  };

  /** Ends the run of a coder stopped at its output limit that used up its refusals: Pi runs no tool that could end it. */
  const endRefusedRun = async (event: TurnEndEvent, ctx: ExtensionContext, current: Snapshot) => {
    const handOvers = handOverOf(ctx);
    await handOvers.record();
    await handOvers.finish({ mayAsk: false });
    // Before the abort, which alone would rest the task as stopped by the user.
    const blocked = stateDraft("blocked", current.round, OUTPUT_LIMIT_REASON);
    isSignalDue = true;
    session.snapshot = applyEntry(session.snapshot, blocked.customType, blocked.data);
    ctx.abort();
    return { entries: [...event.entries, blocked] };
  };

  const runVerb = async (args: string, ctx: ExtensionContext): Promise<OpResult> => {
    const ops = deps(ctx);
    const [verb] = args.trim().split(/\s+/, 1);
    const isStart = verb === "start";
    const heldElsewhere = verb === "init" ? null : await holdTask(ctx);
    if (heldElsewhere !== null) return { ok: false, error: heldElsewhere };
    // Before the start, whose message begins the first turn.
    const categories = isStart ? await sessionCategories(ctx) : undefined;
    const result = await runTaskVerb(ops, args);
    if (categories !== undefined) {
      registerTools(categories);
      if (session.snapshot !== undefined) onTask();
    }
    return result;
  };

  return {
    scouts,

    async command(args, ctx) {
      const result = await runVerb(args, ctx).catch((error): OpResult => ({ ok: false, error: errorText(error) }));
      await releaseAtRest();
      if (!result.ok) ctx.ui.notify(`factory: ${result.error}`, "error");
      else if (result.message) ctx.ui.notify(`factory: ${result.message}`, "info");
    },

    async sessionStart(ctx) {
      await releaseTask();
      outgoing = [];
      ownQuestion = null;
      hasMessaged = isPauseDue = isRunEnding = false;
      session.snapshot = rebuild(ctx.sessionManager.getBranch());
      session.files = undefined;
      handOver = undefined;
      taskRecord = undefined;
      isSignalDue = false;
      resumedTaskId = session.snapshot ? (await sessionRecord(ctx))?.id : undefined;
      if (session.snapshot && !taskTools) {
        // An existing task must start and be resumed even from a folder that is no checkout any more.
        const categories = await sessionCategories(ctx).catch((error) => {
          ctx.ui.notify(`factory: report_finding has the default categories: ${errorText(error)}`, "warning");
          return findingCategories({ isFactoryAgent: true });
        });
        registerTools(categories);
      }
      // A run is active only inside the process that started it: a task loaded in a state that does not rest was interrupted.
      if (session.snapshot === undefined || isResting(session.snapshot.state)) return;
      const heldElsewhere = await holdTask(ctx);
      if (heldElsewhere !== null) return ctx.ui.notify(`factory: ${heldElsewhere}`, "info");
      await resumeTask(deps(ctx), session.snapshot);
      await releaseAtRest();
    },

    sessionTree(ctx) {
      session.snapshot = rebuild(ctx.sessionManager.getBranch());
      session.files = undefined;
    },

    async shutdown() {
      session.disposed = true;
      session.runner.cancel();
      await releaseTask();
    },

    async input(event, ctx) {
      const atRest = session.snapshot;
      if (!atRest) return;
      let route: MessageRoute;
      try {
        const heldElsewhere = await holdTask(ctx);
        if (heldElsewhere !== null) {
          ctx.ui.notify(`factory: the message starts no run: ${heldElsewhere}`, "error");
          return { action: "handled" };
        }
        const isPoolQuestion = atRest.state === "waiting_answer" && atRest.questionMessage !== undefined;
        if (held !== null && isPoolQuestion) return await answerInPool(held.record, event.text, ctx);
        ownQuestion = null;
        route = await routeMessage(deps(ctx), atRest, async () => (await sessionRecord(ctx))?.wave ?? null);
      } catch (error) {
        ctx.ui.notify(`factory: the message starts no run: ${errorText(error)}`, "error");
        await releaseAtRest();
        return { action: "handled" };
      }
      if (route.kind === "merging") {
        ctx.ui.notify("factory: a merge is running, send the message when it has ended", "warning");
        return { action: "handled" };
      }
      if (route.kind === "done") {
        ctx.ui.notify(`factory: this task ${DONE_REFUSAL}`, "error");
        // Only a wave's task refuses a done message, so its record names the wave.
        const { wave, id } = (await sessionRecord(ctx))!;
        await noteUndelivered(wave!, id, event.text);
        await releaseAtRest();
        return { action: "handled" };
      }
      if (route.kind === "blocked") {
        ctx.ui.notify(`factory: the message starts no run: ${route.reason}`, "error");
        await releaseAtRest();
        return { action: "handled" };
      }
      if (route.kind === "into_round") handOver?.steered();
      routed = route;
    },

    async beforeAgentStart(event, ctx) {
      const atRest = session.snapshot;
      if (!atRest) return;
      const route = event.messageType === "user" ? routed : undefined;
      routed = undefined;
      const ops = deps(ctx);
      const opening = route?.kind === "opens" ? route.opening : undefined;
      if (route?.kind === "answer") await resumeOnAnswer(ctx, atRest);
      if (opening !== undefined) startRun(ops, atRest, "message", opening);
      if (session.snapshot?.state === "running") await handOverOf(ctx).open(isOutputStopped(ctx.sessionManager.getBranch()));
      const rolePrompt = await taskFiles(ops, atRest.task).then(
        ({ prompts }) => prompts.coder,
        (error: unknown) => {
          tellUser(ctx, `factory: the coder runs without its repository's role prompt: ${errorText(error)}`, "warning");
        },
      );
      if (rolePrompt) event.systemPromptOptions.sections[ROLE_SECTION] = rolePrompt;
      event.systemPromptOptions.sections[WORKTREE_SECTION] = await worktreeSection(ctx.cwd);
      // The user's message and the conflict both reach the coder in this run.
      const told = opening?.conflict === undefined ? await syncedMessage(ctx) : conflictMessage(atRest.round, opening.conflict);
      const notes = await contractNotes(ctx);
      if (notes === null) return told && { message: { customType: told.customType, content: told.content, display: told.display, details: told.details } };
      // Pi takes one message here.
      const content = told === undefined ? notes : `${told.content}\n\n${notes}`;
      return { message: { customType: told?.customType ?? CODER_MESSAGE_TYPE, content, display: true, details: told?.details } };
    },

    agentStart(ctx) {
      signalReturnedEntries();
      if (session.snapshot?.state === "running") ctx.ui.setStatus(STATUS_KEY, `round ${session.snapshot.round}: coder`);
    },

    async turnEnd(event, ctx) {
      const current = session.snapshot;
      if (current?.state !== "running" || event.outcome !== "completed") return;
      const hasSchemaRefusals = await countSchemaRefusals(event, ctx);
      const isStopped = isOutputStopped(ctx.sessionManager.getBranch());
      if (hasSchemaRefusals && isStopped && !(await handOverOf(ctx).mayCorrect())) return endRefusedRun(event, ctx, current);
      handOverOf(ctx).stepEnded(event.toolResults.map(({ toolName }) => toolName));
      const wasEnding = isRunEnding;
      isRunEnding = false;
      if (hasMessaged || isPauseDue) isPauseDue = await isQuestionOpen();
      hasMessaged = false;
      if (isPauseDue) return;
      const branch = ctx.sessionManager.getBranch();
      const goesOn = event.toolResults.length > 0;
      const drafts = await boundaryDrafts(branch, current.task.settings, { goesOn, hasHandOverTool: true }, () => syncedMessage(ctx));
      if (drafts.some(({ customType }) => customType === OUTPUT_STOP_TYPE)) await handOverOf(ctx).open(true);
      // What waits at the run's last step is the run's end's.
      if (goesOn && (isFetchDue || wasEnding) && !isOutputStopped(branch)) await fetchMessages(ctx, () => false);
      const entries = [...drafts, ...takeOutgoing()];
      // The question the run was to end for is closed meanwhile.
      if (entries.length === 0 && !wasEnding) return;
      handOverOf(ctx).goesOn();
      return { entries: [...event.entries, ...entries], continue: true };
    },

    async refuseBeforePause() {
      if (!isPauseDue) return;
      isPauseDue = await isQuestionOpen();
      if (!isPauseDue) return;
      isRunEnding = true;
      return { block: true, reason: PAUSE_REFUSAL, terminate: true };
    },

    toolCall(event, ctx) {
      if (!session.snapshot) return;
      if (session.snapshot.state === "running" && isOutputStopped(ctx.sessionManager.getBranch())) {
        return event.toolName === CODER_DONE.name ? undefined : { block: true, reason: outputStopRefusal(true), terminate: true };
      }
      const refusal = worktreeRefusal(event.toolName, event.input, ctx.cwd);
      return refusal === null ? undefined : { block: true, reason: refusal };
    },

    async beforeSettle(event, ctx) {
      const current = session.snapshot;
      if (!current || current.state !== "running") return;
      // An aborted run is classified in `agent_settled`, which is also reached when this boundary is skipped.
      if (event.outcome === "aborted") return;
      const isStopped = isOutputStopped(ctx.sessionManager.getBranch());
      const handOvers = handOverOf(ctx);
      const wasPauseDue = isPauseDue;
      isPauseDue = false;
      try {
        await handOvers.record();
        const question = await pausingQuestion();
        if (session.runner.cancelled) return;
        if (question !== null) {
          // What the user typed meanwhile cannot be taken back from Pi's queue: the coder reads it in one more run.
          isPauseDue = ctx.hasPendingMessages();
          if (isPauseDue) return;
          ownQuestion = null;
          askSupervisor(deps(ctx), current, question.text, question.ask, question.id);
          handOvers.closeTurn();
          return;
        }
        const given = (await held?.inbox.fetch(() => false)) ?? [];
        const isAnswered = wasPauseDue || given.some(({ kind }) => kind === "answer" || kind === "returned");
        const goesOnWithAnswer = isAnswered && outgoing.length > 0 && event.outcome === "completed" && !isStopped;
        if (goesOnWithAnswer) {
          handOvers.closeTurn();
          await handOvers.open(false);
          return { entries: [...event.entries, ...(await waitingDrafts(ctx))], continue: true };
        }
      } catch (error) {
        const blocked = stateDraft("blocked", current.round, engineReason(errorText(error)));
        isSignalDue = true;
        session.snapshot = applyEntry(session.snapshot, blocked.customType, blocked.data);
        roundEnd = "blocked";
        return { entries: [...event.entries, blocked] };
      }
      // A run that broke off right after the accepted hand-over has ended: only the short reply after it is missing.
      const hasFailed = event.outcome === "error" && !(await handOvers.isHandedOver());
      // Held until the coder's scouts reported: their reports carry the run on, the round's steps wait for its next end.
      if (!hasFailed && !isStopped) {
        const reports = await scouts.held(() => session.disposed || session.runner.cancelled);
        if (reports.length > 0) {
          handOvers.goesOn();
          return { entries: [...event.entries, ...reports], continue: true };
        }
      }
      const stopReason = isStopped ? OUTPUT_LIMIT_REASON : hasFailed ? "agent_error" : null;
      // A message that waits gets a round of its own, which hands over for itself.
      const isMessageWaiting = outgoing.length > 0 || ctx.hasPendingMessages();
      const handOverAsk = hasFailed ? null : await handOvers.finish({ mayAsk: !isMessageWaiting });
      if (handOverAsk !== null) {
        const ask: CustomMessageEntryDraft = { type: "custom_message", customType: HAND_OVER_ASK_TYPE, content: handOverAsk, display: true };
        return { entries: [...event.entries, ask], continue: true };
      }
      // `current` lacks the hand-over recorded since.
      let result = await endRound(deps(ctx), session.snapshot!, stopReason);
      if (!result.continue) {
        // Came while the round's steps ran: it gets a round of its own before a merge.
        await fetchMessages(ctx, () => false);
        const isRoundDue = outgoing.length > 0 && !session.runner.cancelled;
        if (isRoundDue) result = { entries: [...result.entries, ...messageRoundDrafts(current.round)], continue: true };
      }
      // Pi commits the returned entries: the snapshot follows them without `appendEntry`, their signal once they are written.
      isSignalDue = result.entries.length > 0;
      for (const draft of result.entries) if (draft.type === "custom") session.snapshot = applyEntry(session.snapshot, draft.customType, draft.data);
      roundEnd = session.snapshot?.state;
      const entries = [...event.entries, ...result.entries];
      if (result.continue) await handOvers.open(false);
      return result.continue ? { entries: [...entries, ...(await waitingDrafts(ctx))], continue: true } : { entries };
    },

    async settled(event, ctx) {
      signalReturnedEntries();
      hasMessaged = isPauseDue = isRunEnding = false;
      // An aborted run reaches no `agent_before_settle`.
      if (event.aborted && session.snapshot !== undefined) await handOverOf(ctx).record();
      const current = session.snapshot;
      if (!current) return;
      const ops = deps(ctx);
      const ended = roundEnd === current.state ? roundEnd : undefined;
      roundEnd = undefined;
      // Not awaited: Pi holds back every prompt until this handler returns, `/factory cancel` too.
      const merged = settleRun(ops, current, ended, event.aborted) ? finishMerge(ops, current).catch(() => undefined) : Promise.resolve();
      void merged.then(() => startOnMessages(ctx)).then(releaseAtRest).catch((error: unknown) => {
        if (!session.disposed) ctx.ui.notify(`factory: ${errorText(error)}`, "error");
      });
    },
  };
}

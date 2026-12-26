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
 *   once for `pi.appendEntry`, at the next `agent_start` or `agent_settled` for the entries `agent_before_settle` returns,
 *   as Pi writes those only after the handler
 * - `factory_note` and `factory_ask_supervisor` are declared in `task/coder-tools.ts` and check a call through
 *   `decideNote`/`decideAsk` (`task/tool-outbox.ts`), both shared with thread coders
 * - `report_finding`'s categories are resolved as a launch does, when the session's tools are registered. Where they
 *   cannot be read, `/factory start` fails; a session that already holds a task warns and gets a factory agent's defaults
 * - `factory.yaml` and the role prompts come from the task's base commit, never from the tree the coder edits
 * - The coder's scouts (`scout-tool.ts`) are owed to it: its turn end waits for their reports
 * - Output limits (`task/output-limits.ts`, `boundaryDrafts` shared with thread coders), read from the branch: a turn
 *   end tells the agent to report or stop; after
 *   the stop every tool call is refused and terminates the run, and the round ends `blocked` without its pipeline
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
import type { Static } from "harness-bridge/schema";
import { findingCategories, type FindingCategories } from "memory-store/report-finding";
import type { State } from "../answers.ts";
import { syncRecords } from "../plan/sync-facts.ts";
import { boundarySync, syncDraft, worktreeRefusal } from "../task/worktree-sync.ts";
import { DONE_REFUSAL } from "../task/launch.ts";
import { boundaryDrafts, isOutputStopped, OUTPUT_LIMIT_REASON, OUTPUT_STOP_REFUSAL } from "../task/output-limits.ts";
import {
  askSupervisor,
  conflictMessage,
  endRound,
  finishMerge,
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
  type CommitAsk,
  type OpResult,
  type MessageRoute,
  type OpsDeps,
} from "../task/ops.ts";
import { recordTimeoutsIn } from "../base/run.ts";
import { applyEntry, isResting, messageText, rebuild, type EntryData, type EntryType } from "../task/state.ts";
import { readTask, sessionTask, signalTaskChanged, type TaskRecord } from "../task/tasks.ts";
import { errorText, isRecord } from "../base/util.ts";
import { askRecordedAnswer, askSupervisorTool, handedOverAnswer, NOTE_TOOL, notedAnswer, type AskTurnEnd } from "../task/coder-tools.ts";
import { askTurnRefusal, decideAsk, decideNote } from "../task/tool-outbox.ts";
import { handOver, noteUndelivered, retitleTask, taskRunWave } from "../wave/wave-update.ts";
import { reportAgentFinding, reportFindingTool, taskWork } from "../plan/report-finding.ts";
import { loadThreadRole } from "../agents/thread-agent.ts";
import { launchFindingCategories } from "../agents/thread-launch.ts";
import { taskMapContext } from "../actions/map-tools.ts";
import { registerMapTools } from "./map-tools.ts";
import { createScoutTracker, type ScoutTracker } from "../actions/scout-tool.ts";
import { toolError, toolText } from "../actions/factory-call.ts";
import { AGENT_VALUE, agentValue } from "../base/agent-values.ts";

/** Tag of the system prompt section that carries `.factory/agents/coder.md`. */
const ROLE_SECTION = "factory_role";
/** Tag of the system prompt section that names the task worktree and the repository's main checkout. */
const WORKTREE_SECTION = "factory_worktree";
/** A Pi ask terminates the run. */
const ASK_TURN_END: AskTurnEnd = {
  rule: "Your turn ends with the call",
  snippet: "; the turn ends and the answer comes as the next message",
  instruction: "Stop now",
};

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

/** What a task's Pi session in the checkout `cwd` may report a finding as; coder and documenter share the role file. */
async function sessionFindingCategories(cwd: string): Promise<FindingCategories> {
  return launchFindingCategories(cwd, await loadThreadRole("coder"));
}

/** The text of the last assistant message of a session branch, empty when there is none. */
function lastAssistantText(entries: Iterable<{ type: string }>): string {
  let text = "";
  for (const entry of entries) {
    const { message } = entry as { message?: { role?: unknown; content?: unknown } };
    if (entry.type === "message" && message?.role === "assistant") text = messageText(message);
  }
  return text;
}

/** The tool calls of the session's last assistant message: Pi records the message before it runs any of its calls. */
function lastAssistantToolCalls(entries: Iterable<{ type: string }>): number {
  let calls = 0;
  for (const entry of entries) {
    const { message } = entry as { message?: { role?: unknown; content?: unknown } };
    if (entry.type !== "message" || message?.role !== "assistant") continue;
    calls = Array.isArray(message.content) ? message.content.filter((part) => isRecord(part) && part.type === "toolCall").length : 0;
  }
  return calls;
}

/** The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. */
export interface TaskSession {
  /** The coder's scouts; the factory tool and the supervisor's `scout` tool start them through it. */
  scouts: ScoutTracker;
  /** `/factory` with a task verb: start, init, retry, cancel, reviewed. */
  command(args: string, ctx: ExtensionContext): Promise<void>;
  sessionStart(ctx: ExtensionContext): Promise<void>;
  sessionTree(ctx: ExtensionContext): void;
  shutdown(): void;
  input(event: InputEvent, ctx: ExtensionContext): Promise<InputEventResult | undefined>;
  beforeAgentStart(event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined>;
  agentStart(ctx: ExtensionContext): void;
  turnEnd(event: TurnEndEvent, ctx: ExtensionContext): Promise<TurnEndEventResult | undefined>;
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
  /** `agent_before_settle` returned entries whose signal waits until Pi wrote them. */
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
  // A turn end with the commit message ask open waits for no scout (`agent_before_settle`): a scout then is not owed.
  const scouts = createScoutTracker({ isCoder: () => session.snapshot !== undefined, holds: () => session.snapshot?.state === "running" && commitAsk === undefined });
  /** The state the last `agent_before_settle` pipeline ended in, until `agent_settled` has acted on it. */
  let roundEnd: State | undefined;
  /** The route the `input` handler took for the user message whose run `before_agent_start` starts next. */
  let routed: MessageRoute | undefined;
  /** The commit message ask of a passed round awaiting the coder's answer. */
  let commitAsk: CommitAsk | undefined;
  let taskTools = false;
  /** The factory's record of this session's task, looked up once. */
  let taskRecord: Promise<TaskRecord | undefined> | undefined;
  const sessionRecord = (ctx: ExtensionContext): Promise<TaskRecord | undefined> => {
    taskRecord ??= ownTask(ctx.sessionManager.getSessionId()).catch(() => undefined);
    return taskRecord;
  };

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
      const slash = name.indexOf("/");
      const model = ctx.modelRegistry.find(name.slice(0, slash), name.slice(slash + 1));
      if (model === undefined) return false;
      // Already on it (the runner starts Pi with `--model`): no switch, so no `model_select` that an extension could
      // persist into the worktree's `.pi/settings.json`.
      if (ctx.model?.provider === model.provider && ctx.model.id === model.id) return ctx.modelRegistry.hasConfiguredAuth(model);
      return pi.setModel(model);
    },
    hasPendingMessages: () => ctx.hasPendingMessages(),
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

  /** Merges the mainBranch's tip into a running coder's worktree; the message the coder must read of it, if any. */
  const syncedMessage = async (ctx: ExtensionContext): Promise<CustomMessageEntryDraft | undefined> => {
    const current = session.snapshot;
    if (current?.state !== "running") return;
    const content = await boundarySync(session.runner.run, ctx.cwd, current.task, await sessionRecord(ctx), syncRecords, current.conflictRounds > 0);
    return content === null ? undefined : syncDraft(content);
  };

  /**
   * `report_finding`, `factory_ask_supervisor`, `factory_note`, `map_read` and `map_write` exist in task sessions only:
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
    // A terminating call, so the turn ends with the question. Pi ends a turn early only when every call of the batch
    // terminates, and runs a queued message anyway: the call is refused next to another tool call or while a message
    // is queued, so an accepted question always ends the turn.
    const askTool = askSupervisorTool(ASK_TURN_END);
    pi.registerTool({
      ...askTool,
      async execute(_toolCallId, params: Static<typeof askTool.parameters>, _signal, _onUpdate, ctx) {
        const fail = (text: string) => toolError(`factory_ask_supervisor: ${text}`);
        const current = session.snapshot;
        const outcome = decideAsk(params, current);
        if ("refusal" in outcome) return fail(outcome.refusal);
        const { question, ask } = outcome;
        const turnRefusal = askTurnRefusal(lastAssistantToolCalls(ctx.sessionManager.getBranch()), ctx.hasPendingMessages());
        if (turnRefusal !== null) return fail(turnRefusal);
        // decideAsk accepts only a running task's snapshot.
        askSupervisor(deps(ctx), current!, question, ask ?? undefined);
        return { ...toolText(askRecordedAnswer(ASK_TURN_END), { question }), terminate: true };
      },
    });
    pi.registerTool({
      ...NOTE_TOOL,
      async execute(_toolCallId, { kind, text, task, point }: Static<typeof NOTE_TOOL.parameters>, _signal, _onUpdate, ctx) {
        const fail = (text: string) => toolError(`factory_note: ${text}`);
        const outcome = decideNote({ kind, text, task, point }, session.snapshot, await sessionRecord(ctx));
        if ("refusal" in outcome) return fail(outcome.refusal);
        if ("note" in outcome) {
          record(deps(ctx), "factory-note", outcome.note);
          return toolText(notedAnswer(outcome.note.point), outcome.note);
        }
        const { wave, from, receiver, text: handed } = outcome.handover;
        try {
          return toolText(handedOverAnswer(await handOver(wave, from, receiver, handed)), { kind, text, task });
        } catch (error) {
          return fail(errorText(error));
        }
      },
    });
  };

  const runVerb = async (args: string, ops: OpsDeps): Promise<OpResult> => {
    const isStart = args.trim().split(/\s+/, 1)[0] === "start";
    // Before the start, whose message begins the first turn.
    const categories = isStart ? await sessionFindingCategories(ops.cwd) : undefined;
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
      const result = await runVerb(args, deps(ctx)).catch((error): OpResult => ({ ok: false, error: errorText(error) }));
      if (!result.ok) ctx.ui.notify(`factory: ${result.error}`, "error");
      else if (result.message) ctx.ui.notify(`factory: ${result.message}`, "info");
    },

    async sessionStart(ctx) {
      session.snapshot = rebuild(ctx.sessionManager.getBranch());
      session.files = undefined;
      taskRecord = undefined;
      isSignalDue = false;
      resumedTaskId = session.snapshot ? (await sessionRecord(ctx))?.id : undefined;
      if (session.snapshot && !taskTools) {
        // An existing task must start and be resumed even from a folder that is no checkout any more.
        const categories = await sessionFindingCategories(ctx.cwd).catch((error) => {
          ctx.ui.notify(`factory: report_finding has the default categories: ${errorText(error)}`, "warning");
          return findingCategories({ isFactoryAgent: true });
        });
        registerTools(categories);
      }
      // A run is active only inside the process that started it: a task loaded in a state that does not rest was interrupted.
      if (session.snapshot && !isResting(session.snapshot.state)) await resumeTask(deps(ctx), session.snapshot);
    },

    sessionTree(ctx) {
      session.snapshot = rebuild(ctx.sessionManager.getBranch());
      session.files = undefined;
    },

    shutdown() {
      session.disposed = true;
      session.runner.cancel();
    },

    async input(event, ctx) {
      const atRest = session.snapshot;
      if (!atRest) return;
      let route: MessageRoute;
      try {
        route = await routeMessage(deps(ctx), atRest, async () => (await sessionRecord(ctx))?.wave ?? null);
      } catch (error) {
        ctx.ui.notify(`factory: the message starts no run: ${errorText(error)}`, "error");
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
        return { action: "handled" };
      }
      if (route.kind === "blocked") {
        ctx.ui.notify(`factory: the message starts no run: ${route.reason}`, "error");
        return { action: "handled" };
      }
      routed = route;
    },

    async beforeAgentStart(event, ctx) {
      const atRest = session.snapshot;
      if (!atRest) return;
      const route = event.messageType === "user" ? routed : undefined;
      routed = undefined;
      const ops = deps(ctx);
      const opening = route?.kind === "opens" ? route.opening : undefined;
      if (route?.kind === "answer") resumeAnswered(ops, atRest);
      if (opening !== undefined) startRun(ops, atRest, "message", opening);
      // A `factory.yaml` that does not parse is reported by the round, not here.
      const taskFilesNow = await taskFiles(ops, atRest.task).catch(() => undefined);
      if (taskFilesNow?.prompts.coder) event.systemPromptOptions.sections[ROLE_SECTION] = taskFilesNow.prompts.coder;
      event.systemPromptOptions.sections[WORKTREE_SECTION] = await worktreeSection(ctx.cwd);
      // The user's message and the conflict both reach the coder in this run.
      if (opening?.conflict !== undefined) return { message: conflictMessage(atRest.round, opening.conflict) };
      const synced = await syncedMessage(ctx);
      if (synced !== undefined) return { message: { customType: synced.customType, content: synced.content, display: synced.display } };
    },

    agentStart(ctx) {
      signalReturnedEntries();
      if (session.snapshot?.state === "running") ctx.ui.setStatus(STATUS_KEY, `round ${session.snapshot.round}: coder`);
    },

    async turnEnd(event, ctx) {
      const current = session.snapshot;
      if (current?.state !== "running" || event.outcome !== "completed") return;
      const drafts = await boundaryDrafts(ctx.sessionManager.getBranch(), current.task.settings, event.toolResults.length > 0, () => syncedMessage(ctx));
      if (drafts.length === 0) return;
      return { entries: [...event.entries, ...drafts], continue: true };
    },

    toolCall(event, ctx) {
      if (!session.snapshot) return;
      if (session.snapshot.state === "running" && isOutputStopped(ctx.sessionManager.getBranch())) {
        return { block: true, reason: OUTPUT_STOP_REFUSAL, terminate: true };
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
      // Held until the coder's scouts reported: their reports carry the run on, the round's steps wait for its next end.
      if (event.outcome !== "error" && commitAsk === undefined && !isStopped) {
        const reports = await scouts.held(() => session.disposed || session.runner.cancelled);
        if (reports.length > 0) return { entries: [...event.entries, ...reports], continue: true };
      }
      const asked = commitAsk;
      const stopReason = isStopped ? OUTPUT_LIMIT_REASON : event.outcome === "error" ? "agent_error" : null;
      const answer = lastAssistantText(ctx.sessionManager.getBranch());
      const { result, commitAsk: nextAsk } = await endRound(deps(ctx), current, { stopReason, answer }, asked);
      commitAsk = nextAsk;
      // Pi commits the returned entries: the snapshot follows them without `appendEntry`, their signal once they are written.
      isSignalDue = result.entries.length > 0;
      for (const draft of result.entries) if (draft.type === "custom") session.snapshot = applyEntry(session.snapshot, draft.customType, draft.data);
      roundEnd = session.snapshot?.state;
      const entries = [...event.entries, ...result.entries];
      return result.continue ? { entries, continue: true } : { entries };
    },

    async settled(event, ctx) {
      signalReturnedEntries();
      const current = session.snapshot;
      if (!current) return;
      const ops = deps(ctx);
      const ended = roundEnd === current.state ? roundEnd : undefined;
      roundEnd = undefined;
      // Not awaited: Pi holds back every prompt until this handler returns, `/factory cancel` too.
      if (settleRun(ops, current, ended, event.aborted)) void finishMerge(ops, current).catch(() => undefined);
    },
  };
}

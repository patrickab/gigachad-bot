// Live, resumable events on the t3 fork: scope `{ session }` follows the thread's `orchestration.subscribeThread`
// stream, scope `{ all: true }` the shell's `orchestration.subscribeShell` stream (`session.updated`, `session.deleted`).
// - Without `from` the fork subscription is opened at the call, so nothing between the call and the first `next()`
//   is lost; its snapshot only seeds the state. A cursor resumes with `afterSequence`; the fork answers a resume it
//   cannot replay with a snapshot, which rejects `cursor_expired`
// - Session scope: the thread's record and runs are kept as state; `threadValueEvents` turns one stream value into
//   zero or more contract events. The emitted non-item events depend only on the state before the value and the value
// - The fork's `thread.deleted` becomes `session.deleted`, after which the session iteration ends: the fork's stream
//   only goes quiet. A deleted session cannot be resumed (its thread reads as gone: `not_found`)
// - All scope: the shell's `thread.removed` stands for an archive and a deletion alike, and the shell coalesces a
//   thread's queued values (live and on resume differently), so a removal's sequence is not the deletion's. A removal
//   of a gone thread is a deletion when the thread's replayed `thread.deleted` lies at or before it; `session.deleted`
//   then carries that event's time and sequence (its cursor), so it replays exactly. Once per iteration and thread;
//   a resume skips a deletion at or before its cursor. Trap: values of other threads between the deletion and its
//   removal may come again on a resume from the deletion's cursor
// - `session.updated` comes with every thread-record event and with every change of the derived status; its
//   `updatedAt` is stamped as the fork's projection does, but a change of `updatedAt` alone is not announced
// - `turn.started` when a run first reaches a started status, `turn.ended` when it first ends (`turnResultOf`)
// - A run event keeps the output `run.output-submitted` set earlier (`mergeRunUpdate`); a run whose result needs
//   them is read for its assistant text and usage (`withRunResultFacts`) before its value becomes events
// - Dialogs (only on a harness `dialogs.ts` declares them for): `dialog.requested` with the first waiting
//   `approval_request` / `user_input_request` item of a runtime request, `dialog.ended` with the first update that
//   ends a request the iteration knows open (from the snapshot, a pending `runtime-request.updated` or its item).
//   The fork sends an ended request more than once (the orchestrator's record, then the harness's), so the open and
//   the announced requests are state, carried in the cursor; the fork never merges these values on a replay.
//   An approval request of a gated Pi session (`piToolHooks.ts`) is no dialog: its id is kept as hidden (state,
//   carried in the cursor until it ends) and it raises neither event, whichever of its item and record comes first
// - `item.added` / `item.updated` from the fork's `turn-item.updated` values, each item mapped whole by
//   `transcriptItems.ts` (the subscription asks for no text deltas, so every value holds the whole item). The first
//   event of an id in one iteration is `item.added`, every later one `item.updated`; a resumed iteration starts anew
// - Trap: the fork's wire projection strips the bodies of some item kinds (tool output, file change texts,
//   checkpoint files). An ended item of those kinds is read whole with `orchestration.getTurnItem` before mapping,
//   so it equals the transcript's; a running one stays as streamed (a tool call's `input` may be summarized)
// - An ended Pi fold or prune record is mapped from the session's items and fold records before it (`contextEdits.ts`):
//   they are read from the stored transcript and mapped as `transcript.ts` maps them, so the live item equals the
//   stored one. Trap: on a resume the transcript is read as it is now, so a fold whose turns were rolled back since
//   may map otherwise
// - `context.usage` whenever a run, run attempt or provider turn value changes the session's usage, derived from the
//   kept records by `contextUsage.ts`'s one rule (a rewind's rolled back runs no longer count), so an event equals
//   what `contextUsage` answers at that point. A provider turn value is merged over the kept one, as the fork does:
//   a field it leaves out (Codex's turn end has no `tokenUsage`) keeps its earlier value
// - `status` items from the provider session values (`provider-session.*`), mapped by `statusItems.ts`: unlike the
//   other items, which keys were seen and their lines are state carried in the cursor (the fork keeps no history),
//   so they replay exactly and a key seen before the resume point is updated, not added again
// - `pending.updated` after every value that changes the session's pending list, derived by `pendingMessages.ts`'s one
//   rule from the runs, the texts of the queued runs' messages (`message.updated`) and the unread steer items; the
//   texts and steer items are state carried in the cursor. Trap: on resume a queued run's `queueHeld` is read as the
//   fork holds it now, not as it was at the cursor
// - The fork merges repeated streaming updates of one item, live and more so on replay: a resume may leave out item
//   updates a later one supersedes, so only non-item events replay exactly; `pending.updated` of steers derives from
//   items and may lose a superseded step the same way
// - A session cursor holds the value's sequence, the event's index within that value and the state the events need
//   before the value: every run's status, the provider turns' token usage, the dialogs, the status lines and the
//   pending messages' sources (a rewind later rolls back ended runs
//   and a provider turn's usage may change, so neither is derivable from the fork afterwards). On resume the thread
//   record, the run records and the run attempts (fixed once created) are read from the fork as they are now, so a
//   replayed `session.updated` may show later thread fields (title, pin) than the original did; the sequence of
//   non-item events is the same
// - Values are deduplicated by sequence: the fork may overlap a replay and the live tail
// - Ending the iteration interrupts the subscription on the fork; after `close()` an open iteration ends.
//   Trap: an iterable without `from` that is never iterated holds its subscription until `close()`
// - Declares the capabilities it supports in `CAPABILITIES` (none: events are required)
// Works with `engine.ts` (delegates here), `mapping.ts` (summaries, turn results, turn ids), `transcriptItems.ts`
// (item mapping), `transcript.ts` (the items before a fold record), `contextUsage.ts` (usage records),
// `statusItems.ts`, `pendingMessages.ts` and `wire.ts`.
import {
  EngineError,
  type Capability,
  type ContextUsage,
  type Cursor,
  type EngineEvent,
  type HarnessId,
  type PendingMessage,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
} from "harness-bridge";

import {
  sessionContextUsage,
  type T3ProviderTurn,
  type T3RunAttempt,
  type T3TokenUsage,
  type T3UsageRecords,
} from "./contextUsage";
import { isContextEditRecord } from "./contextEdits";
import { translatingWireErrors } from "./errors";
import {
  dialogOutcomeOf,
  encodeDialogRequestId,
  isDialogHarness,
  isOpenDialogItem,
  toDialogRequest,
  type T3RuntimeRequest,
} from "./dialogs";
import {
  encodeTurnId,
  harnessSessionIdOf,
  isRunEnded,
  mergeRunUpdate,
  nativeSessionIdOf,
  toSessionSummary,
  turnResultOf,
} from "./mapping";
import { isPiToolApprovalItem } from "./piToolHooks";
import {
  forgetDequeuedMessage,
  isSamePendingList,
  pendingMessagesOf,
  queuedMessageTexts,
  trackQueuedMessage,
  trackSteerItem,
  type T3ConversationMessage,
} from "./pendingMessages";
import {
  applyProviderSessionStatuses,
  currentStatusLines,
  type StatusLineEntry,
  type StatusLines,
  type T3ProviderSession,
} from "./statusItems";
import { withRunResultFacts } from "./threadRuns";
import { mapStoredHistory, storedTranscript, type MappedHistory } from "./transcript";
import { toTranscriptItems, type T3TurnItem } from "./transcriptItems";
import type { Wire } from "./wire";
import type {
  T3ProviderThread,
  T3Run,
  T3RunOutputSubmitted,
  T3RunStatus,
  T3Thread,
  T3ThreadProjection,
} from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set();

const STARTED_RUN_STATUSES: ReadonlySet<T3RunStatus> = new Set(["starting", "running", "waiting"]);
const RUN_EVENT_TYPES: ReadonlySet<string> = new Set(["run.created", "run.updated"]);
const RUN_OUTPUT_EVENT_TYPE = "run.output-submitted";
const RUN_ATTEMPT_EVENT_TYPES: ReadonlySet<string> = new Set(["run-attempt.created", "run-attempt.updated"]);
const TURN_ITEM_EVENT_TYPE = "turn-item.updated";
const PROVIDER_TURN_EVENT_TYPE = "provider-turn.updated";
const PROVIDER_THREAD_EVENT_TYPE = "provider-thread.updated";
const THREAD_DELETED_EVENT_TYPE = "thread.deleted";
const MESSAGE_EVENT_TYPE = "message.updated";
const RUNTIME_REQUEST_EVENT_TYPE = "runtime-request.updated";
/** Provider session events whose payload is the whole provider session. */
const PROVIDER_SESSION_EVENT_TYPES: ReadonlySet<string> = new Set(["provider-session.attached", "provider-session.updated"]);
const PROVIDER_SESSION_DETACHED_EVENT_TYPE = "provider-session.detached";
/** Item kinds whose bodies the fork's wire projection (`projectTurnItemForWire`) strips or caps. */
const WIRE_PROJECTED_ITEM_TYPES: ReadonlySet<string> = new Set([
  "dynamic_tool",
  "command_execution",
  "file_change",
  "checkpoint",
  "notification",
  "handoff",
  "subagent",
]);
const ENDED_ITEM_STATUSES: ReadonlySet<string> = new Set(["completed", "failed", "cancelled", "interrupted"]);
/** Thread events whose payload is the whole thread record (the fork's `applyToProjection`). */
const THREAD_RECORD_EVENT_TYPES: ReadonlySet<string> = new Set([
  "thread.created",
  "thread.archived",
  "thread.unarchived",
  "thread.settled",
  "thread.unsettled",
  "thread.snoozed",
  "thread.unsnoozed",
  "thread.auto-settle-set",
  "thread.pinned",
  "thread.unpinned",
  "thread.pin-reordered",
  "thread.active-reordered",
  "thread.tags-updated",
  "thread.tool-overrides-updated",
  "thread.visited",
  "thread.marked-unread",
  "thread.metadata-updated",
  "thread.pull-request-synced",
  "thread.issue-synced",
  "thread.runtime-mode-updated",
  "thread.interaction-mode-updated",
  "thread.model-selection-updated",
  "thread.provider-switched",
  "thread.guest-share-updated",
]);
// The fork's projection stamps the thread's `updatedAt` with every event's time except these.
const EVENT_TYPES_KEEPING_UPDATED_AT: ReadonlySet<string> = new Set([
  "thread.pull-request-link-updated",
  "thread.visit-recorded",
]);

/** A contract event before the cursor, session and time of its stream value are attached. */
export type EventBody<Event = EngineEvent> = Event extends EngineEvent ? Omit<Event, "cursor" | "session" | "at"> : never;

/** One value of the thread stream, as far as this module reads it. */
type ThreadStreamValue =
  | {
      kind: "snapshot";
      snapshotSequence: number;
      projection: T3ThreadProjection &
        Pick<T3UsageRecords, "providerTurns" | "attempts"> & {
          runtimeRequests: T3RuntimeRequest[];
          providerSessions: T3ProviderSession[];
          messages: T3ConversationMessage[];
          turnItems: T3TurnItem[];
        };
    }
  | { kind: "event"; sequence: number; event: { type: string; occurredAt: string; payload: unknown; cleanup?: boolean } }
  | { kind: "text-delta"; sequence: number; occurredAt: string }
  | { kind: "unknown-event"; sequence: number }
  | { kind: "synchronized" };
type SequencedThreadValue = Exclude<ThreadStreamValue, { kind: "snapshot" | "synchronized" }>;
type ThreadEventValue = Extract<ThreadStreamValue, { kind: "event" }>;

/** The shell stream's thread record: a thread with the status of its latest run. */
type T3ShellThread = T3Thread & { status: T3RunStatus | "idle"; latestRunId: string | null };

/** One value of the shell stream; a snapshot with `resolvedRepositoryIdentityRoots` is a project refresh. */
type ShellStreamValue =
  | { kind: "snapshot"; resolvedRepositoryIdentityRoots?: string[] }
  | { kind: "thread.updated"; sequence: number; thread: T3ShellThread }
  | { kind: "thread.removed"; sequence: number; threadId: string }
  | { kind: string; sequence?: number };
type ShellThreadValue = Extract<ShellStreamValue, { kind: "thread.updated" | "thread.removed" }>;
/** An all scope event before its cursor is attached. */
type AllScopeEventBody = EventBody<Extract<EngineEvent, { type: "session.updated" | "session.deleted" }>> & {
  session: SessionId;
  at: string;
};

/**
 * What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by
 * id, the contract item ids this iteration has announced, the fork's ids of the runtime requests known open and
 * of those announced by `dialog.requested`, the status lines seen, the texts of the queued runs' messages by message
 * id and the unread steer items by item id.
 */
export type ThreadState = {
  thread: T3Thread;
  runs: Map<string, T3Run>;
  attempts: Map<string, T3RunAttempt>;
  providerTurns: Map<string, T3ProviderTurn>;
  harnessSessionId: string | undefined;
  announcedItems: Set<string>;
  openDialogs: Set<string>;
  requestedDialogs: Set<string>;
  hiddenRequests: Set<string>;
  statusLines: StatusLines;
  queuedMessageTexts: Map<string, string>;
  unreadSteers: Map<string, T3TurnItem>;
};

type SessionCursor = {
  scope: "session";
  session: string;
  sequence: number;
  index: number;
  runStatuses: [runId: string, status: T3RunStatus][];
  providerTurns: T3ProviderTurn[];
  /** Absent before the harness has started the session. */
  harnessSessionId?: string;
  openDialogs: string[];
  requestedDialogs: string[];
  hiddenRequests: string[];
  statusLines: [key: string, line: StatusLineEntry][];
  queuedMessageTexts: [messageId: string, text: string][];
  unreadSteers: T3TurnItem[];
};
type AllCursor = { scope: "all"; sequence: number };

export function events(
  wire: Wire,
  scope: { session: SessionId } | { all: true },
  from?: Cursor,
): AsyncIterable<EngineEvent> {
  if ("session" in scope) {
    const liveValues = from === undefined ? openThreadStream(wire, scope.session) : undefined;
    return followSession(wire, scope.session, liveValues, from);
  }
  const liveValues = from === undefined ? openShellStream(wire) : undefined;
  return followAllSessions(wire, liveValues, from);
}

/**
 * The contract events one thread stream value makes, in order; updates `state` to after the value.
 * The one place a thread stream value becomes events. `history`: the session's items and fold records before the
 * value's turn item, needed only by a fold or prune record (`historyBeforeContextEditRecord`).
 */
export function threadValueEvents(state: ThreadState, value: SequencedThreadValue, history: MappedHistory): EventBody[] {
  const pendingBefore = pendingMessagesIn(state);
  const bodies = valueEvents(state, value, history);
  const pending = pendingMessagesIn(state);
  return isSamePendingList(pendingBefore, pending) ? bodies : [...bodies, { type: "pending.updated", pending }];
}

function valueEvents(state: ThreadState, value: SequencedThreadValue, history: MappedHistory): EventBody[] {
  if (value.kind !== "event") return [];
  const { type, payload, occurredAt } = value.event;
  const isUpdatedAtStamped = value.event.cleanup !== true && !EVENT_TYPES_KEEPING_UPDATED_AT.has(type);
  if (isUpdatedAtStamped) state.thread = { ...state.thread, updatedAt: occurredAt };
  if (RUN_EVENT_TYPES.has(type)) return withContextUsageChange(state, () => runEvents(state, payload as T3Run));
  if (type === RUN_OUTPUT_EVENT_TYPE) {
    const { runId, output } = payload as T3RunOutputSubmitted;
    const run = state.runs.get(runId);
    if (run !== undefined) state.runs.set(runId, { ...run, output });
    return [];
  }
  if (RUN_ATTEMPT_EVENT_TYPES.has(type)) {
    const attempt = payload as T3RunAttempt;
    return withContextUsageChange(state, () => {
      state.attempts.set(attempt.id, attempt);
      return [];
    });
  }
  if (type === PROVIDER_TURN_EVENT_TYPE) {
    const reportedProviderTurn = payload as T3ProviderTurn;
    return withContextUsageChange(state, () => {
      // Codex's turn-end update leaves out the `tokenUsage` its usage update carried; the fork's projection merges too.
      const providerTurn = { ...state.providerTurns.get(reportedProviderTurn.id), ...reportedProviderTurn };
      state.providerTurns.set(providerTurn.id, providerTurn);
      return [];
    });
  }
  if (type === PROVIDER_THREAD_EVENT_TYPE) {
    const providerThread = payload as T3ProviderThread;
    const harnessSessionId = nativeSessionIdOf(providerThread);
    const isNews = providerThread.appThreadId === state.thread.id && harnessSessionId !== state.harnessSessionId;
    if (!isNews || harnessSessionId === undefined) return [];
    state.harnessSessionId = harnessSessionId;
    return [{ type: "session.updated", summary: summaryOf(state) }];
  }
  if (type === MESSAGE_EVENT_TYPE) {
    trackQueuedMessage(state.queuedMessageTexts, state.runs.values(), payload as T3ConversationMessage);
    return [];
  }
  if (type === TURN_ITEM_EVENT_TYPE) {
    const item = payload as T3TurnItem;
    trackSteerItem(state.unreadSteers, item);
    return [...itemEvents(state, item, history), ...dialogRequestedEvents(state, item)];
  }
  if (type === RUNTIME_REQUEST_EVENT_TYPE) return dialogEndedEvents(state, payload as T3RuntimeRequest);
  if (PROVIDER_SESSION_EVENT_TYPES.has(type)) return statusEvents(state, payload as T3ProviderSession, occurredAt);
  if (type === PROVIDER_SESSION_DETACHED_EVENT_TYPE) {
    const { providerSessionId } = payload as { providerSessionId: string };
    return statusEvents(state, { id: providerSessionId, extensionStatuses: [] }, occurredAt);
  }
  if (type === THREAD_DELETED_EVENT_TYPE) return [{ type: "session.deleted" }];
  if (THREAD_RECORD_EVENT_TYPES.has(type)) {
    state.thread = payload as T3Thread;
    return [{ type: "session.updated", summary: summaryOf(state) }];
  }
  return [];
}

function runEvents(state: ThreadState, reportedRun: T3Run): EventBody[] {
  const previous = state.runs.get(reportedRun.id);
  const run = mergeRunUpdate(previous, reportedRun);
  const statusBefore = summaryOf(state).status;
  state.runs.set(run.id, run);
  forgetDequeuedMessage(state.queuedMessageTexts, run);
  const turn = encodeTurnId({ threadId: run.threadId, runId: run.id });
  const bodies: EventBody[] = [];

  const hadEnded = previous !== undefined && isRunEnded(previous);
  const hadStarted = previous !== undefined && (STARTED_RUN_STATUSES.has(previous.status) || hadEnded);
  if (!hadStarted && STARTED_RUN_STATUSES.has(run.status)) bodies.push({ type: "turn.started", turn });
  const result = turnResultOf(run);
  if (!hadEnded && result !== undefined) bodies.push({ type: "turn.ended", turn, result });

  const summary = summaryOf(state);
  if (summary.status !== statusBefore) bodies.push({ type: "session.updated", summary });
  return bodies;
}

function itemEvents(state: ThreadState, forkItem: T3TurnItem, history: MappedHistory): EventBody[] {
  const harness = state.thread.providerInstanceId as HarnessId;
  return toTranscriptItems(forkItem, harness, history.items, history.foldRecords).map((item): EventBody => {
    const isAnnounced = state.announcedItems.has(item.id);
    state.announcedItems.add(item.id);
    return { type: isAnnounced ? "item.updated" : "item.added", item };
  });
}

function statusEvents(
  state: ThreadState,
  providerSession: Pick<T3ProviderSession, "id" | "extensionStatuses">,
  at: string,
): EventBody[] {
  const seen = { threadId: state.thread.id, runs: state.runs.values(), at };
  const changes = applyProviderSessionStatuses(state.statusLines, providerSession, seen);
  return changes.map(({ item, isFirstSeen }): EventBody => ({ type: isFirstSeen ? "item.added" : "item.updated", item }));
}

/** `dialog.requested` for the first waiting item of a runtime request; none for any other item. */
function dialogRequestedEvents(state: ThreadState, item: T3TurnItem): EventBody[] {
  const isDialogSession = isDialogHarness(state.thread.providerInstanceId as HarnessId);
  if (isPiToolApprovalItem(item)) {
    if (isOpenDialogItem(item)) state.hiddenRequests.add(item.requestId);
    state.openDialogs.delete(item.requestId);
    return [];
  }
  if (!isDialogSession || !isOpenDialogItem(item) || state.requestedDialogs.has(item.requestId)) return [];
  state.openDialogs.add(item.requestId);
  state.requestedDialogs.add(item.requestId);
  return [{ type: "dialog.requested", request: toDialogRequest(item) }];
}

/** `dialog.ended` for the first update that ends a runtime request known open; a pending one is kept as open. */
function dialogEndedEvents(state: ThreadState, request: T3RuntimeRequest): EventBody[] {
  if (!isDialogHarness(state.thread.providerInstanceId as HarnessId)) return [];
  const outcome = dialogOutcomeOf(request);
  if (state.hiddenRequests.has(request.id)) {
    if (outcome !== undefined) state.hiddenRequests.delete(request.id);
    return [];
  }
  if (outcome === undefined) {
    state.openDialogs.add(request.id);
    return [];
  }
  if (!state.openDialogs.has(request.id)) return [];
  state.openDialogs.delete(request.id);
  state.requestedDialogs.delete(request.id);
  return [{ type: "dialog.ended", requestId: encodeDialogRequestId(state.thread.id, request.id), outcome }];
}

/** The events `applyValue` makes, followed by `context.usage` when it changed the session's usage. */
function withContextUsageChange(state: ThreadState, applyValue: () => EventBody[]): EventBody[] {
  const usageBefore = contextUsageOf(state);
  const bodies = applyValue();
  const usage = contextUsageOf(state);
  const isChanged = usage.usedTokens !== usageBefore.usedTokens || usage.windowTokens !== usageBefore.windowTokens;
  return isChanged ? [...bodies, { type: "context.usage", usage }] : bodies;
}

function pendingMessagesIn(state: ThreadState): PendingMessage[] {
  return pendingMessagesOf({
    runs: state.runs.values(),
    messageTexts: state.queuedMessageTexts,
    turnItems: state.unreadSteers.values(),
  });
}

function contextUsageOf(state: ThreadState): ContextUsage {
  return sessionContextUsage({
    providerTurns: [...state.providerTurns.values()],
    attempts: [...state.attempts.values()],
    runs: [...state.runs.values()],
  });
}

/** The value with a run carrying the facts its result needs (`withRunResultFacts`); any other value as is. */
async function valueWithRunResultFacts(
  wire: Wire,
  state: ThreadState,
  value: SequencedThreadValue,
): Promise<SequencedThreadValue> {
  if (value.kind !== "event" || !RUN_EVENT_TYPES.has(value.event.type)) return value;
  const reportedRun = value.event.payload as T3Run;
  const run = await withRunResultFacts(wire, mergeRunUpdate(state.runs.get(reportedRun.id), reportedRun));
  return { ...value, event: { ...value.event, payload: run } };
}

/** The value with an ended item the wire projection stripped read whole from the fork; any other value as is. */
async function withWholeItem(wire: Wire, value: SequencedThreadValue): Promise<SequencedThreadValue> {
  if (value.kind !== "event" || value.event.type !== TURN_ITEM_EVENT_TYPE) return value;
  const streamedItem = value.event.payload as T3TurnItem;
  const isStripped = WIRE_PROJECTED_ITEM_TYPES.has(streamedItem.type) && ENDED_ITEM_STATUSES.has(streamedItem.status);
  if (!isStripped) return value;
  const { item } = await translatingWireErrors(
    wire.call<{ item: T3TurnItem | null }>("orchestration.getTurnItem", {
      threadId: streamedItem.threadId,
      itemId: streamedItem.id,
    }),
  );
  return item === null ? value : { ...value, event: { ...value.event, payload: item } };
}

/** For an ended fold or prune record: the session's history before it, mapped as the transcript maps it; else none. */
async function historyBeforeContextEditRecord(
  wire: Wire,
  state: ThreadState,
  value: SequencedThreadValue,
): Promise<MappedHistory> {
  const noHistory: MappedHistory = { items: [], foldRecords: [] };
  if (value.kind !== "event" || value.event.type !== TURN_ITEM_EVENT_TYPE) return noHistory;
  const record = value.event.payload as T3TurnItem & { toolName?: string | null };
  const isEndedRecord = isContextEditRecord(record.toolName ?? null) && ENDED_ITEM_STATUSES.has(record.status);
  if (!isEndedRecord) return noHistory;
  const storedItems = await storedTranscript(wire, state.thread.id as SessionId);
  const recordIndex = storedItems.findIndex((item) => item.id === record.id);
  const storedItemsBefore = recordIndex === -1 ? storedItems : storedItems.slice(0, recordIndex);
  return mapStoredHistory(storedItemsBefore, state.thread.providerInstanceId as HarnessId);
}

function summaryOf(state: ThreadState): SessionSummary {
  return toSessionSummary({
    thread: state.thread,
    runs: [...state.runs.values()],
    harnessSessionId: state.harnessSessionId,
  });
}

async function* followSession(
  wire: Wire,
  session: SessionId,
  liveValues: AsyncIterator<ThreadStreamValue> | undefined,
  from: Cursor | undefined,
): AsyncGenerator<EngineEvent> {
  const start = liveValues === undefined ? await resumeSession(wire, session, from as Cursor) : undefined;
  const values = start?.values ?? (liveValues as AsyncIterator<ThreadStreamValue>);
  let state = start?.state;
  const resumedSequence = start?.cursor.sequence;
  const resumedIndex = start?.cursor.index ?? -1;
  let lastSequence = resumedSequence === undefined ? -1 : resumedSequence - 1;
  try {
    while (true) {
      const step = await nextUntilClosed(wire, values);
      if (step.done) return;
      const value = step.value;
      if (value.kind === "synchronized") continue;
      if (value.kind === "snapshot") {
        if (state !== undefined) throw expiredCursor();
        const { thread, runs, providerThreads, attempts, providerTurns, runtimeRequests } = value.projection;
        const { providerSessions, messages, turnItems } = value.projection;
        const unreadSteers = new Map<string, T3TurnItem>();
        for (const item of turnItems) trackSteerItem(unreadSteers, item);
        const approvalRequestIds = new Set(turnItems.filter(isPiToolApprovalItem).map((item) => item.requestId));
        const pendingRequests = runtimeRequests.filter((request) => request.status === "pending");
        const isApproval = (request: T3RuntimeRequest) => approvalRequestIds.has(request.id);
        state = {
          thread,
          runs: byId(runs),
          attempts: byId(attempts),
          providerTurns: byId(providerTurns),
          harnessSessionId: harnessSessionIdOf(thread, providerThreads),
          announcedItems: new Set(),
          openDialogs: new Set(pendingRequests.filter((request) => !isApproval(request)).map((request) => request.id)),
          requestedDialogs: new Set(),
          hiddenRequests: new Set(pendingRequests.filter(isApproval).map((request) => request.id)),
          statusLines: currentStatusLines(thread.id, providerSessions, runs),
          queuedMessageTexts: queuedMessageTexts(runs, messages),
          unreadSteers,
        };
        lastSequence = value.snapshotSequence;
        continue;
      }
      if (state === undefined) throw new EngineError("unavailable", `The fork's stream of ${session} began without a snapshot`);
      if (value.sequence <= lastSequence) continue;
      lastSequence = value.sequence;

      const cursorState = cursorStateOf(state);
      const at = occurredAtOf(value);
      const wholeValue = await untilClosed(wire, withWholeItem(wire, value));
      if (wholeValue === undefined) return;
      const completeValue = await untilClosed(wire, valueWithRunResultFacts(wire, state, wholeValue));
      if (completeValue === undefined) return;
      const history = await untilClosed(wire, historyBeforeContextEditRecord(wire, state, completeValue));
      if (history === undefined) return;
      const bodies = threadValueEvents(state, completeValue, history);
      const isResumedValue = value.sequence === resumedSequence;
      for (const [index, body] of bodies.entries()) {
        if (isResumedValue && index <= resumedIndex) continue;
        const cursor: SessionCursor = { scope: "session", session, sequence: value.sequence, index, ...cursorState };
        yield { ...body, cursor: JSON.stringify(cursor) as Cursor, session, at } as EngineEvent;
      }
      if (bodies.some((body) => body.type === "session.deleted")) return;
    }
  } finally {
    await values.return?.();
  }
}

/** Rebuilds the state a session cursor names and subscribes from its value on. */
async function resumeSession(wire: Wire, session: SessionId, from: Cursor) {
  const cursor = decodeCursor(from);
  if (cursor.scope !== "session" || cursor.session !== session) {
    throw new EngineError("invalid_input", `Cursor ${from} does not resume the events of session ${session}`);
  }
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection & Pick<T3UsageRecords, "attempts">>("orchestration.getThreadProjection", {
      threadId: session,
      fields: ["runs", "attempts"],
    }),
  );
  const statusAtCursorById = new Map(cursor.runStatuses);
  const runsAtCursor = projection.runs
    .filter((run) => statusAtCursorById.has(run.id))
    .map((run) => ({ ...run, status: statusAtCursorById.get(run.id)! }));
  const state: ThreadState = {
    thread: projection.thread,
    runs: byId(runsAtCursor),
    attempts: byId(projection.attempts),
    providerTurns: byId(cursor.providerTurns),
    announcedItems: new Set(),
    openDialogs: new Set(cursor.openDialogs),
    requestedDialogs: new Set(cursor.requestedDialogs),
    harnessSessionId: cursor.harnessSessionId,
    hiddenRequests: new Set(cursor.hiddenRequests),
    statusLines: new Map(cursor.statusLines),
    queuedMessageTexts: new Map(cursor.queuedMessageTexts),
    unreadSteers: new Map(cursor.unreadSteers.map((item) => [item.id, item])),
  };
  const values = openThreadStream(wire, session, cursor.sequence - 1);
  return { cursor, state, values };
}

function cursorStateOf(
  state: ThreadState,
): Omit<SessionCursor, "scope" | "session" | "sequence" | "index"> {
  const runStatuses = [...state.runs.values()].map((run): [string, T3RunStatus] => [run.id, run.status]);
  const providerTurns = [...state.providerTurns.values()].flatMap(({ id, runAttemptId, tokenUsage }) =>
    tokenUsage === undefined ? [] : [{ id, runAttemptId, tokenUsage: readTokenUsageFields(tokenUsage) }],
  );
  return {
    runStatuses,
    providerTurns,
    ...(state.harnessSessionId === undefined ? {} : { harnessSessionId: state.harnessSessionId }),
    openDialogs: [...state.openDialogs],
    requestedDialogs: [...state.requestedDialogs],
    hiddenRequests: [...state.hiddenRequests],
    statusLines: [...state.statusLines],
    queuedMessageTexts: [...state.queuedMessageTexts],
    unreadSteers: [...state.unreadSteers.values()],
  };
}

/** Only the fields this adapter reads: the fork's record carries more, which would only grow the cursor. */
function readTokenUsageFields({ usedTokens, maxTokens, updatedAt }: T3TokenUsage): T3TokenUsage {
  return { usedTokens, maxTokens, updatedAt };
}

function byId<Record extends { id: string }>(records: Record[]): Map<string, Record> {
  return new Map(records.map((record) => [record.id, record]));
}

function occurredAtOf(value: SequencedThreadValue): string {
  if (value.kind === "event") return value.event.occurredAt;
  if (value.kind === "text-delta") return value.occurredAt;
  return new Date().toISOString();
}

async function* followAllSessions(
  wire: Wire,
  liveValues: AsyncIterator<ShellStreamValue> | undefined,
  from: Cursor | undefined,
): AsyncGenerator<EngineEvent> {
  const resumeSequence = from === undefined ? undefined : allCursorSequence(from);
  const values = liveValues ?? openShellStream(wire, resumeSequence);
  let lastSequence = resumeSequence ?? -1;
  let isFirstValue = true;
  const deletedThreads = new Set<string>();
  try {
    while (true) {
      const step = await nextUntilClosed(wire, values);
      if (step.done) return;
      const value = step.value;
      const isAuthoritativeSnapshot = value.kind === "snapshot" && !("resolvedRepositoryIdentityRoots" in value);
      const isAcceptedSnapshot = isFirstValue && resumeSequence === undefined;
      isFirstValue = false;
      if (isAuthoritativeSnapshot && !isAcceptedSnapshot) throw expiredCursor();
      if (!isShellThreadValue(value) || value.sequence <= lastSequence) continue;
      lastSequence = value.sequence;
      const isAnnouncedDeletion = value.kind === "thread.removed" && deletedThreads.has(value.threadId);
      if (isAnnouncedDeletion) continue;
      const event = await untilClosed(wire, shellThreadEvent(wire, value));
      if (event === undefined) return;
      if (event === null) continue;
      if (event.body.type === "session.deleted") {
        // A deletion at or before the resumed cursor was yielded before it.
        if (event.sequence <= (resumeSequence ?? -1)) continue;
        deletedThreads.add(event.body.session);
      }
      const cursor: AllCursor = { scope: "all", sequence: event.sequence };
      yield { ...event.body, cursor: JSON.stringify(cursor) as Cursor } as EngineEvent;
    }
  } finally {
    await values.return?.();
  }
}

function isShellThreadValue(value: ShellStreamValue): value is ShellThreadValue {
  return value.kind === "thread.updated" || value.kind === "thread.removed";
}

/**
 * The all scope's event of a shell thread value and the sequence its cursor holds; `null` for a removal that is no
 * deletion. A deletion's sequence is that of the thread's `thread.deleted`: the shell's removal value coalesces it
 * with later changes of the thread, differently live and on a resume.
 */
async function shellThreadEvent(
  wire: Wire,
  value: ShellThreadValue,
): Promise<{ sequence: number; body: AllScopeEventBody } | null> {
  if (value.kind === "thread.updated") {
    const summary = shellThreadSummary(value.thread, await currentHarnessSessionId(wire, value.thread));
    const body: AllScopeEventBody = { type: "session.updated", summary, session: summary.id, at: summary.updatedAt };
    return { sequence: value.sequence, body };
  }
  if (!(await isThreadGone(wire, value.threadId))) return null;
  const deletion = await deletionOf(wire, value);
  if (deletion === null) return null;
  const body: AllScopeEventBody = { type: "session.deleted", session: value.threadId as SessionId, at: deletion.event.occurredAt };
  return { sequence: deletion.sequence, body };
}

/** Read anew for each value: the shell's record leaves it out, and a rewind may change it. A deleted thread has none. */
async function currentHarnessSessionId(wire: Wire, thread: T3Thread): Promise<string | undefined> {
  if ((thread.activeProviderThreadId ?? null) === null) return undefined;
  try {
    const { providerThreads } = await translatingWireErrors(
      wire.call<T3ThreadProjection>("orchestration.getThreadProjection", {
        threadId: thread.id,
        fields: ["providerThreads"],
      }),
    );
    return harnessSessionIdOf(thread, providerThreads);
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return undefined;
    throw error;
  }
}

async function isThreadGone(wire: Wire, threadId: string): Promise<boolean> {
  try {
    await translatingWireErrors(wire.call("orchestration.getThreadProjection", { threadId, fields: [] }));
    return false;
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return true;
    throw error;
  }
}

/**
 * A gone thread's `thread.deleted` when the removal covers it (at or after its sequence), else `null`.
 * The thread's events are replayed from ever further before the removal until the deletion is among them.
 */
async function deletionOf(
  wire: Wire,
  removal: Extract<ShellThreadValue, { kind: "thread.removed" }>,
): Promise<ThreadEventValue | null> {
  for (let distance = 1; ; distance *= 2) {
    const afterSequence = Math.max(removal.sequence - distance, 0);
    const deletion = await replayedDeletionOf(wire, removal.threadId, afterSequence);
    if (deletion !== undefined) return deletion.sequence <= removal.sequence ? deletion : null;
    if (afterSequence === 0) {
      throw new EngineError("unavailable", `The fork replays no deletion of the removed thread ${removal.threadId}`);
    }
  }
}

/** The thread's `thread.deleted` value among its events after `afterSequence`, if the fork replays it. */
async function replayedDeletionOf(
  wire: Wire,
  threadId: string,
  afterSequence: number,
): Promise<ThreadEventValue | undefined> {
  const values = openThreadStream(wire, threadId, afterSequence, { requestCompletionMarker: true });
  try {
    while (true) {
      const step = await translatingWireErrors(values.next());
      // The marker ends the replay; a snapshot means the fork does not replay from there.
      if (step.done || step.value.kind === "synchronized" || step.value.kind === "snapshot") return undefined;
      const value = step.value;
      if (value.kind === "event" && value.event.type === THREAD_DELETED_EVENT_TYPE) return value;
    }
  } finally {
    await values.return?.();
  }
}

/** The shell's thread as `getSession` answers it: its latest run's status is the one run the status derives from. */
function shellThreadSummary(thread: T3ShellThread, harnessSessionId: string | undefined): SessionSummary {
  const latestRuns: T3Run[] =
    thread.status === "idle"
      ? []
      : [{ id: thread.latestRunId ?? "", threadId: thread.id, ordinal: 0, userMessageId: "", status: thread.status }];
  return toSessionSummary({ thread, runs: latestRuns, harnessSessionId });
}

function allCursorSequence(from: Cursor): number {
  const cursor = decodeCursor(from);
  if (cursor.scope !== "all") throw new EngineError("invalid_input", `Cursor ${from} does not resume scope { all: true }`);
  return cursor.sequence;
}

function decodeCursor(from: Cursor): SessionCursor | AllCursor {
  let cursor: unknown;
  try {
    cursor = JSON.parse(from);
  } catch {
    cursor = undefined;
  }
  const isCursor =
    typeof cursor === "object" &&
    cursor !== null &&
    "scope" in cursor &&
    "sequence" in cursor &&
    typeof cursor.sequence === "number";
  if (!isCursor) throw new EngineError("invalid_input", `Not an events cursor: ${from}`);
  return cursor as SessionCursor | AllCursor;
}

function expiredCursor(): EngineError {
  return new EngineError("cursor_expired", "The fork no longer replays the events after this cursor; re-read the transcript");
}

function openThreadStream(
  wire: Wire,
  threadId: string,
  afterSequence?: number,
  options: { requestCompletionMarker?: boolean } = {},
): AsyncIterator<ThreadStreamValue> {
  const resume = afterSequence === undefined ? {} : { afterSequence };
  const payload = { threadId, ...resume, ...options };
  return wire.stream<ThreadStreamValue>("orchestration.subscribeThread", payload)[Symbol.asyncIterator]();
}

function openShellStream(wire: Wire, afterSequence?: number): AsyncIterator<ShellStreamValue> {
  const resume = afterSequence === undefined ? {} : { afterSequence };
  return wire.stream<ShellStreamValue>("orchestration.subscribeShell", resume)[Symbol.asyncIterator]();
}

/** The next value; the iteration ends when the client closed the wire, other failures reject as `EngineError`. */
async function nextUntilClosed<Value>(wire: Wire, values: AsyncIterator<Value>): Promise<IteratorResult<Value>> {
  const step = await untilClosed(wire, translatingWireErrors(values.next()));
  return step ?? { done: true, value: undefined };
}

/** The operation's result, or `undefined` when it failed because the client closed the wire. */
async function untilClosed<Result>(wire: Wire, operation: Promise<Result>): Promise<Result | undefined> {
  try {
    return await operation;
  } catch (error) {
    if (wire.isClosed) return undefined;
    throw error;
  }
}

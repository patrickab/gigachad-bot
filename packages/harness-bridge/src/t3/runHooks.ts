// Run hooks on the t3 fork (`createSession`'s `hooks`, `attachHooks`): callbacks run client-side by one Engine connection.
// - Registrations are per connection and session (`RunHookRegistry`, one per `T3Engine`); they end with
//   `deleteSession`, `close` or the thread's deletion. A session without hooks costs nothing: no
//   subscription, no call
// - A followed session has exactly one `orchestration.subscribeThread` stream (`SessionFollower`). Registering resolves
//   once its snapshot is applied, so no later run end is missed; runs that ended before the snapshot are not reported
// - A run end is found as `events.ts` finds `turn.ended` (`isRunEnded`, first time only) and its result is mapped as
//   `awaitTurn` maps it (`withRunResultFacts`, `turnResultOf`); `finalText` is the run's last non-blank assistant
//   item of the stored transcript
// - `onRunEnd` calls run one at a time per session, in run end order. `continue` sends the message as a new run, queued
//   behind a follow-up that started meanwhile; `stop` cancels every queued run and interrupts one that already started
// - `onUsage` follows `provider-turn.updated` values carrying `tokenUsage` for a provider turn of an active run; calls
//   never overlap and coalesce to the latest update; `stop` interrupts that run while it is still active
// - A throwing hook counts as its neutral answer (`done`, `continue`). A failing follow-up action (send, cancel,
//   interrupt) is dropped: no caller waits for it, and the session's state shows its outcome
// - `beforeTool` (capability `toolHooks`, declared here; pi-bare and claude-bare have it): `createSession` rejects
//   `unsupported` on any other harness, and on Claude for `alsoTools` it cannot gate, before a thread exists. A gated
//   session is launched with runtime mode `approval-required`, which the fork keeps on the thread: `attachHooks`
//   reads it to require `beforeTool` exactly on gated sessions, also on a new connection. Sessions without `beforeTool` launch `full-access`, as ever
// - A session's tool gate (`ToolGate`: its `beforeTool`'s `alsoTools`) is fixed for its lifetime: `createSession` and
//   `setAgent` (`sessionSetup.ts`) build its definition with `gatedAgent`, which adds the Pi gate; Claude's definition
//   carries none (`isToolGateInDefinition`)
// - The approval path is the harness's own (Pi: `piToolHooks.ts`, Claude: `claudeToolHooks.ts`, whose request is
//   completed from the call's tool item, remembered by tool use id); what any harness needs is here: `decide` is looked
//   up in the follower's hooks at each request, so a request waits while no connection has one registered and is
//   decided once `attachHooks` registers one (the snapshot holds it open); each request is decided once per follower;
//   a throwing `decide` denies with `beforeTool hook failed`; a deny reason goes out as one line; `writes` resolves a
//   harness's write target against the session's workspace
// Works with `engine.ts` (delegates here), `threadRuns.ts` (subscription, run fold, result facts), `mapping.ts`
// (results, live run usage), `contextUsage.ts` (context usage), `turnControl.ts` (send, interrupt, cancel),
// `transcript.ts` (final text), `transcriptItems.ts` (a Claude call's name and input), `piToolHooks.ts` and
// `claudeToolHooks.ts` (each harness's gate and approval requests).
import { isAbsolute, resolve } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Awaitable,
  type Capability,
  type HarnessId,
  type Json,
  type RunEnd,
  type RunEndDecision,
  type RunHooks,
  type RunUsage,
  type SessionId,
  type ToolCallRequest,
  type ToolDecision,
  type TranscriptItem,
  type UsageDecision,
} from "harness-bridge";

import {
  answerClaudeToolApproval,
  CLAUDE_HARNESS,
  claudeToolApprovalOf,
  claudeToolUseIdOf,
  claudeWriteTargetOf,
  isClaudeHarness,
  requireClaudeGateableTools,
  type ClaudeToolApproval,
} from "./claudeToolHooks";
import { translatingWireErrors, unsupported } from "./errors";
import { sessionContextUsage, type T3ProviderTurn, type T3RunAttempt, type T3UsageRecords } from "./contextUsage";
import { encodeTurnId, isRunActive, isRunEnded, liveRunUsage, turnResultOf, type T3RunWithFacts } from "./mapping";
import {
  answerPiToolApproval,
  piToolApprovalOf,
  piWriteTargetOf,
  withPiToolGate,
  type PiToolApproval,
} from "./piToolHooks";
import { applyToRuns, isAssistantTextItemOf, subscribeThread, withRunResultFacts } from "./threadRuns";
import { storedTranscript } from "./transcript";
import { toTranscriptItems, type T3TurnItem } from "./transcriptItems";
import {
  cancelRuns,
  interrupt,
  projectionOf,
  send,
  type HarnessCapabilities,
  type UnprovenCapabilitiesByHarness,
} from "./turnControl";
import type { Wire } from "./wire";
import type { T3Thread, T3ThreadStreamItem } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["toolHooks"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "codex-bare": ["toolHooks"],
};

const RUN_ATTEMPT_EVENT_TYPES: ReadonlySet<string> = new Set(["run-attempt.created", "run-attempt.updated"]);
const PROVIDER_TURN_EVENT_TYPE = "provider-turn.updated";
const TURN_ITEM_EVENT_TYPE = "turn-item.updated";
const THREAD_DELETED_EVENT_TYPE = "thread.deleted";
const RUN_END_FALLBACK: RunEndDecision = { action: "done" };
const USAGE_FALLBACK: UsageDecision = "continue";
const FAILED_HOOK_DECISION: ToolDecision = { allow: false, reason: "beforeTool hook failed" };
/** The fork's runtime modes of a session created with and without `beforeTool`. */
const GATED_RUNTIME_MODE = "approval-required";
const UNGATED_RUNTIME_MODE = "full-access";

/** The thread stream's snapshot with the usage records and turn items the followed session reads. */
type SnapshotWithUsageRecords = Extract<T3ThreadStreamItem, { kind: "snapshot" }> & {
  projection: Pick<T3UsageRecords, "providerTurns" | "attempts"> & { turnItems: T3TurnItem[] };
};

/**
 * What a tool call writes before its path is resolved: nothing, the file a path names (`path` as the input carries
 * it, unchecked), or targets that cannot be derived.
 */
export type WriteTarget = "none" | "unknown" | { path: Json | undefined };

/** What gates a session's tool calls for its lifetime: the `alsoTools` of the `beforeTool` it was created with. */
export type ToolGate = { alsoTools: string[] };

/** Rejects `unsupported` / `toolHooks` when `hooks` gate tool calls the harness cannot gate. */
export function requireHookSupport(
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
  hooks: RunHooks | undefined,
): void {
  const beforeTool = hooks?.beforeTool;
  if (beforeTool === undefined) return;
  if (!capabilitiesOf(harness).has("toolHooks")) throw unsupported("toolHooks");
  if (isClaudeHarness(harness)) requireClaudeGateableTools(beforeTool.alsoTools ?? []);
}

/** The tool gate a session created with `hooks` keeps for its lifetime; `undefined` without `beforeTool`. */
export function toolGateOf(hooks: RunHooks | undefined): ToolGate | undefined {
  const beforeTool = hooks?.beforeTool;
  return beforeTool === undefined ? undefined : { alsoTools: beforeTool.alsoTools ?? [] };
}

/** Whether a gated session's definition carries its gate; Claude's gate is its runtime mode alone (`runtimeModeFor`). */
export function isToolGateInDefinition(harness: HarnessId): boolean {
  return !isClaudeHarness(harness);
}

/** `agent` as a session gated by `toolGate` loads it: with the harness's gate where its definition carries one. */
export function gatedAgent(agent: AgentDefinition, harness: HarnessId, toolGate: ToolGate | undefined): AgentDefinition {
  if (toolGate === undefined || !isToolGateInDefinition(harness)) return agent;
  return withPiToolGate(agent, toolGate.alsoTools);
}

/** Whether the session of `thread` was created with `beforeTool`, read from the runtime mode the fork keeps for it. */
export function isGatedThread(thread: T3Thread): boolean {
  return thread.runtimeMode === GATED_RUNTIME_MODE;
}

/** The runtime mode a session created with `hooks` is launched in; it marks the session gated for `attachHooks`. */
export function runtimeModeFor(hooks: RunHooks | undefined): string {
  return hooks?.beforeTool === undefined ? UNGATED_RUNTIME_MODE : GATED_RUNTIME_MODE;
}

/** Rejects `not_found` for an unknown session and `invalid_input` when `beforeTool` is given exactly where it must not be. */
export async function attachHooks(wire: Wire, registry: RunHookRegistry, id: SessionId, hooks: RunHooks): Promise<void> {
  const { thread } = await projectionOf(wire, id);
  const isGated = isGatedThread(thread);
  const isBeforeToolGiven = hooks.beforeTool !== undefined;
  if (isGated && !isBeforeToolGiven) {
    throw new EngineError("invalid_input", `Session ${id} was created with beforeTool; attach it with one`);
  }
  if (!isGated && isBeforeToolGiven) {
    throw new EngineError("invalid_input", `Session ${id} was created without beforeTool; attach it without one`);
  }
  await registry.register(id, hooks);
}

/** The hooked sessions of one Engine connection. */
export class RunHookRegistry {
  private readonly followers = new Map<SessionId, SessionFollower>();

  constructor(
    private readonly wire: Wire,
    private readonly capabilitiesOf: HarnessCapabilities,
  ) {}

  /** Registers `hooks` for `session`, replacing this connection's earlier ones; resolves once the session is followed. */
  async register(session: SessionId, hooks: RunHooks): Promise<void> {
    const isFollowNeeded = hooks.onRunEnd !== undefined || hooks.onUsage !== undefined || hooks.beforeTool !== undefined;
    if (!isFollowNeeded) return this.unregister(session);
    const current = this.followers.get(session);
    if (current !== undefined) {
      current.hooks = hooks;
      return;
    }
    const follower = new SessionFollower(this.wire, session, hooks, this.capabilitiesOf, () => {
      if (this.followers.get(session) === follower) this.followers.delete(session);
    });
    this.followers.set(session, follower);
    await follower.started;
  }

  unregister(session: SessionId): void {
    this.followers.get(session)?.stop();
    this.followers.delete(session);
  }

  unregisterAll(): void {
    for (const follower of this.followers.values()) follower.stop();
    this.followers.clear();
  }
}

/** Follows one hooked session's thread stream and calls its hooks; see the header. */
class SessionFollower {
  /** Resolves once the stream's snapshot is applied; rejects when the stream fails before it. */
  readonly started: Promise<void>;
  private readonly values: AsyncIterator<T3ThreadStreamItem>;
  private readonly stopped: Promise<void>;
  private resolveStopped!: () => void;
  private isStopped = false;

  private readonly runs = new Map<string, T3RunWithFacts>();
  private readonly reportedRunIds = new Set<string>();
  private readonly attempts = new Map<string, T3RunAttempt>();
  private readonly providerTurns = new Map<string, T3ProviderTurn>();
  private readonly decidedRequestIds = new Set<string>();
  /** A Claude session's tool items by Claude's tool use id: its approval requests name their call only by that. */
  private readonly claudeToolItems = new Map<string, T3TurnItem>();
  private workspace: string | null = null;
  private isClaudeSession = false;

  private runEndReports: Promise<void> = Promise.resolve();
  private latestUsage: { runId: string; usage: RunUsage } | undefined;
  private isUsageCallRunning = false;

  constructor(
    private readonly wire: Wire,
    private readonly session: SessionId,
    public hooks: RunHooks,
    private readonly capabilitiesOf: HarnessCapabilities,
    onEnded: () => void,
  ) {
    this.values = subscribeThread(wire, session)[Symbol.asyncIterator]();
    this.stopped = new Promise((resolve) => (this.resolveStopped = resolve));
    this.started = new Promise((resolve, reject) => {
      void this.follow(resolve, reject).finally(onEnded);
    });
  }

  stop(): void {
    if (this.isStopped) return;
    this.isStopped = true;
    this.resolveStopped();
    void this.values.return?.();
  }

  private async follow(markStarted: () => void, failStart: (error: unknown) => void): Promise<void> {
    try {
      for (let item = await this.nextValue(); item !== undefined; item = await this.nextValue()) {
        if (item.kind === "snapshot") {
          this.seed(item as SnapshotWithUsageRecords);
          markStarted();
        } else {
          this.apply(item);
        }
      }
    } catch (error) {
      failStart(error);
    } finally {
      this.stop();
      // No effect once started: only a stream that ended before its snapshot fails the registration.
      failStart(new EngineError("unavailable", `The fork ended the subscription of thread ${this.session}`));
    }
  }

  /** The stream's next value; `undefined` once stopped or ended. */
  private async nextValue(): Promise<T3ThreadStreamItem | undefined> {
    const step = await Promise.race([translatingWireErrors(this.values.next()), this.stopped.then(() => undefined)]);
    if (step === undefined || step.done || this.isStopped) return undefined;
    return step.value;
  }

  private seed(snapshot: SnapshotWithUsageRecords): void {
    applyToRuns(this.runs, snapshot);
    for (const run of this.runs.values()) if (isRunEnded(run)) this.reportedRunIds.add(run.id);
    for (const attempt of snapshot.projection.attempts) this.attempts.set(attempt.id, attempt);
    for (const providerTurn of snapshot.projection.providerTurns) this.providerTurns.set(providerTurn.id, providerTurn);
    this.workspace = snapshot.projection.thread.worktreePath;
    this.isClaudeSession = isClaudeHarness(snapshot.projection.thread.providerInstanceId);
    // Every tool item first, so an approval request finds its call wherever the projection lists it.
    for (const item of snapshot.projection.turnItems) this.rememberToolItem(item);
    for (const item of snapshot.projection.turnItems) this.offerToolCall(item);
  }

  private apply(item: T3ThreadStreamItem): void {
    if (item.kind !== "event") return;
    const { type, payload } = item.event;
    if (type === THREAD_DELETED_EVENT_TYPE) return this.stop();
    if (RUN_ATTEMPT_EVENT_TYPES.has(type)) {
      const attempt = payload as T3RunAttempt;
      this.attempts.set(attempt.id, attempt);
      return;
    }
    if (type === PROVIDER_TURN_EVENT_TYPE) {
      const reported = payload as T3ProviderTurn;
      // Codex's turn-end update leaves out the `tokenUsage` its usage update carried; merged as `events.ts` does.
      const providerTurn = { ...this.providerTurns.get(reported.id), ...reported };
      this.providerTurns.set(providerTurn.id, providerTurn);
      if (reported.tokenUsage !== undefined) this.offerUsage(providerTurn);
      return;
    }
    if (type === TURN_ITEM_EVENT_TYPE) {
      this.rememberToolItem(payload as T3TurnItem);
      return this.offerToolCall(payload as T3TurnItem);
    }
    if (applyToRuns(this.runs, item)) this.reportNewRunEnds();
  }

  private reportNewRunEnds(): void {
    for (const run of this.runs.values()) {
      if (!isRunEnded(run) || this.reportedRunIds.has(run.id)) continue;
      this.reportedRunIds.add(run.id);
      this.runEndReports = this.runEndReports.then(() => ignoringFailure(this.reportRunEnd(run.id)));
    }
  }

  private async reportRunEnd(runId: string): Promise<void> {
    const onRunEnd = this.hooks.onRunEnd;
    if (this.isStopped || onRunEnd === undefined) return;
    const runEnd = await this.runEndOf(runId);
    const decision = await answerOrFallback(() => onRunEnd(runEnd), RUN_END_FALLBACK);
    if (this.isStopped) return;
    switch (decision.action) {
      case "done":
        return;
      case "continue":
        return this.sendNextRun(decision.message);
      case "stop":
        return this.dropQueuedRuns();
    }
  }

  private async runEndOf(runId: string): Promise<RunEnd> {
    const run = await withRunResultFacts(this.wire, this.runs.get(runId)!);
    const result = turnResultOf(run);
    if (result === undefined) throw new Error(`Run ${runId} was reported ended without a result`);
    const finalText = await this.finalTextOf(runId);
    return { session: this.session, turn: encodeTurnId({ threadId: this.session, runId }), result, finalText };
  }

  private async finalTextOf(runId: string): Promise<string | null> {
    const items = (await storedTranscript(this.wire, this.session)) as (T3TurnItem & { text?: string })[];
    const assistantTexts = items.filter((item) => isAssistantTextItemOf(runId, item)).map((item) => item.text!);
    return assistantTexts.at(-1) ?? null;
  }

  /** Sends `text` as the next run; queued behind a follow-up run that started meanwhile. */
  private async sendNextRun(text: string): Promise<void> {
    const message = [{ type: "text" as const, text }];
    try {
      await send(this.wire, this.session, { message }, this.capabilitiesOf);
    } catch (error) {
      const isSessionBusy = error instanceof EngineError && error.code === "conflict";
      if (!isSessionBusy) throw error;
      await send(this.wire, this.session, { message, delivery: "queue" }, this.capabilitiesOf);
    }
  }

  /** Cancels every queued run and interrupts a run that started from the queue, leaving the session idle. */
  private async dropQueuedRuns(): Promise<void> {
    const { runs } = await projectionOf(this.wire, this.session);
    const queuedRuns = runs.filter((run) => run.status === "queued");
    // A queued run may start between the read and its cancel: the fork refuses that cancel, the interrupt stops it.
    await Promise.allSettled(queuedRuns.map((run) => cancelRuns(this.wire, this.session, [run])));
    await interrupt(this.wire, this.session);
  }

  private offerUsage(providerTurn: T3ProviderTurn): void {
    if (this.hooks.onUsage === undefined) return;
    const attempt = providerTurn.runAttemptId == null ? undefined : this.attempts.get(providerTurn.runAttemptId);
    const run = attempt === undefined ? undefined : this.runs.get(attempt.runId);
    if (run === undefined || !isRunActive(run)) return;
    const records = {
      providerTurns: [...this.providerTurns.values()],
      attempts: [...this.attempts.values()],
      runs: [...this.runs.values()],
    };
    const usage: RunUsage = {
      session: this.session,
      turn: encodeTurnId({ threadId: this.session, runId: run.id }),
      run: liveRunUsage(records, run.id),
      context: sessionContextUsage(records),
    };
    this.latestUsage = { runId: run.id, usage };
    if (!this.isUsageCallRunning) void this.deliverUsage();
  }

  /** Calls `onUsage` with the latest update until none is left; one call at a time. */
  private async deliverUsage(): Promise<void> {
    this.isUsageCallRunning = true;
    try {
      while (this.latestUsage !== undefined && !this.isStopped) {
        const { runId, usage } = this.latestUsage;
        this.latestUsage = undefined;
        const onUsage = this.hooks.onUsage;
        if (onUsage === undefined) return;
        const decision = await answerOrFallback(() => onUsage(usage), USAGE_FALLBACK);
        if (decision === "stop" && !this.isStopped) await ignoringFailure(this.interruptActiveRun(runId));
      }
    } finally {
      this.isUsageCallRunning = false;
    }
  }

  private async interruptActiveRun(runId: string): Promise<void> {
    const run = this.runs.get(runId);
    if (run !== undefined && isRunActive(run)) await interrupt(this.wire, this.session);
  }

  private rememberToolItem(item: T3TurnItem): void {
    if (!this.isClaudeSession) return;
    const toolUseId = claudeToolUseIdOf(item);
    if (toolUseId !== undefined) this.claudeToolItems.set(toolUseId, item);
  }

  /** Decides the tool call an open approval request `item` asks for, once; any other item is ignored. */
  private offerToolCall(item: T3TurnItem): void {
    const piApproval = piToolApprovalOf(item);
    if (piApproval !== undefined) {
      const deny = (decision: ToolDecision) => answerPiToolApproval(this.wire, this.session, piApproval, decision);
      return this.decideOnce(piApproval, () => this.decidePiToolCall(piApproval), deny);
    }
    if (!this.isClaudeSession) return;
    const claudeApproval = claudeToolApprovalOf(item, CLAUDE_HARNESS);
    if (claudeApproval === undefined) return;
    const deny = (decision: ToolDecision) => answerClaudeToolApproval(this.wire, this.session, claudeApproval, decision);
    this.decideOnce(claudeApproval, () => this.decideClaudeToolCall(claudeApproval), deny);
  }

  /** Runs `decideCall` once per request; when it fails, denies the call so the turn does not hang on it. */
  private decideOnce(
    approval: { requestId: string },
    decideCall: () => Promise<void>,
    answer: (decision: ToolDecision) => Promise<void>,
  ): void {
    if (this.decidedRequestIds.has(approval.requestId)) return;
    this.decidedRequestIds.add(approval.requestId);
    const denyOnFailure = decideCall().catch((error: unknown) =>
      answer({ allow: false, reason: `beforeTool could not decide: ${error instanceof Error ? error.message : String(error)}` }),
    );
    void ignoringFailure(denyOnFailure);
  }

  private async decidePiToolCall(approval: PiToolApproval): Promise<void> {
    const { toolCallId, toolName, input } = approval.call;
    const request: ToolCallRequest = {
      session: this.session,
      turn: encodeTurnId({ threadId: this.session, runId: this.runIdOf(approval) }),
      callId: toolCallId,
      name: toolName,
      input: input as Json,
      writes: writesOf(piWriteTargetOf(toolName, input as Json), this.workspace),
    };
    const decision = await this.decide(request);
    if (this.isStopped) return;
    await answerPiToolApproval(this.wire, this.session, approval, decision);
  }

  /** Completes the request from the call's tool item: the approval carries neither name nor input. */
  private async decideClaudeToolCall(approval: ClaudeToolApproval): Promise<void> {
    const toolItem = this.claudeToolItems.get(approval.toolUseId);
    if (toolItem === undefined) {
      throw new Error(`Approval request ${approval.requestId} names tool use ${approval.toolUseId}, which has no item`);
    }
    // Decided once per request: the item is not needed again.
    this.claudeToolItems.delete(approval.toolUseId);
    // A web tool's item maps to a `native` transcript item, not a `tool_call`: the item itself stands for its input.
    const call = toTranscriptItems(toolItem, CLAUDE_HARNESS, [], []).find(isToolCallItem);
    const request: ToolCallRequest = {
      session: this.session,
      turn: encodeTurnId({ threadId: this.session, runId: this.runIdOf(approval) }),
      callId: call?.callId ?? approval.toolUseId,
      name: call?.name ?? toolItem.title ?? toolItem.type,
      input: call?.input ?? (toolItem as unknown as Json),
      writes: writesOf(claudeWriteTargetOf(toolItem), this.workspace),
    };
    const decision = await this.decide(request);
    if (this.isStopped) return;
    await answerClaudeToolApproval(this.wire, this.session, approval, decision);
  }

  /** The run an approval request belongs to: its item's, else the active one. */
  private runIdOf(approval: { requestId: string; runId: string | null }): string {
    const runId = approval.runId ?? [...this.runs.values()].find(isRunActive)?.id;
    if (runId === undefined) throw new Error(`Approval request ${approval.requestId} belongs to no run`);
    return runId;
  }

  /** The registered `decide`'s answer, its deny reason on one line; a throwing `decide` denies. */
  private async decide(request: ToolCallRequest): Promise<ToolDecision> {
    const beforeTool = this.hooks.beforeTool;
    // `attachHooks` requires `beforeTool` on a gated session, so only a session created without it gets here.
    if (beforeTool === undefined) throw new Error(`Session ${this.session} asked for a tool decision without beforeTool`);
    const decision = await answerOrFallback(() => beforeTool.decide(request), FAILED_HOOK_DECISION);
    return decision.allow ? decision : { allow: false, reason: oneLine(decision.reason) };
  }
}

/** The contract's `writes` of a call whose target is `target`, a relative path resolved against `workspace`. */
export function writesOf(target: WriteTarget, workspace: string | null): string[] | "unknown" {
  if (target === "none") return [];
  if (target === "unknown" || typeof target.path !== "string") return "unknown";
  // A harness may expand these prefixes (`~` home, `@` stripped), so the path they name is not derivable here.
  const isExpandedByHarness = target.path.startsWith("~") || target.path.startsWith("@");
  if (target.path === "" || isExpandedByHarness) return "unknown";
  if (isAbsolute(target.path)) return [resolve(target.path)];
  return workspace === null ? "unknown" : [resolve(workspace, target.path)];
}

function isToolCallItem(item: TranscriptItem): item is Extract<TranscriptItem, { type: "tool_call" }> {
  return item.type === "tool_call";
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

/** The hook's answer, or `fallback` when it throws: the contract's neutral answer of a failing hook. */
async function answerOrFallback<Answer>(hook: () => Awaitable<Answer>, fallback: Answer): Promise<Answer> {
  try {
    return await hook();
  } catch {
    return fallback;
  }
}

/** A follow-up action nobody awaits: its failure is dropped, the session's state shows its outcome. */
async function ignoringFailure(action: Promise<void>): Promise<void> {
  try {
    await action;
  } catch {
    return;
  }
}

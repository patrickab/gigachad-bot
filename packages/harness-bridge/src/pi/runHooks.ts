// Runs a program's run hooks for the sessions of one engine connection: calls them as the sessions run and carries out
// what they answer. Hooks survive a lost connection to the service; what fails in them is logged with its session.
import {
  EngineError,
  type Awaitable,
  type Cursor,
  type Engine,
  type EngineEvent,
  type RunEnd,
  type RunEndDecision,
  type RunHooks,
  type RunUsage,
  type SessionId,
  type SessionSummary,
  type StepDecision,
  type ToolDecision,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageDecision,
} from "harness-bridge";

import type { ServiceClient } from "./client";
import {
  RUN_USAGE_METHODS,
  SESSION_METHODS,
  STEP_HOOK_METHODS,
  TOOL_HOOK_METHODS,
  type NextAskInput,
  type RunUsageReport,
  type SessionInput,
  type StepAsk,
  type ToolCallAsk,
  type ToolGate,
} from "./wire/operations";
import type { ServiceMethod } from "./wire/protocol";

const RUN_END_FALLBACK: RunEndDecision = { action: "done" };
const FAILED_HOOK_DECISION: ToolDecision = { allow: false, reason: "beforeTool hook failed" };
const FAILED_STEP_DECISION: StepDecision = { action: "continue" };
const USAGE_FALLBACK: UsageDecision = "continue";
const MAX_RESUME_ATTEMPTS = 5;
const RESUME_PAUSE_MS = 200;

/** What a session's creation fixes for the hooks it can have. */
export type HookSetup = { toolGate: ToolGate | undefined; hasStepHook: boolean };

/** An ask of the service that waits for a hook's decision. */
type Ask = { requestId: string };

/** The service methods behind one hook the service waits on. */
type AskMethods<HookAsk extends Ask, Decision> = {
  isHooked: ServiceMethod<SessionInput, boolean>;
  next: ServiceMethod<NextAskInput, HookAsk | null>;
  decide: ServiceMethod<{ requestId: string; decision: Decision }, void>;
};

const TOOL_CALL_ASKS: AskMethods<ToolCallAsk, ToolDecision> = {
  isHooked: TOOL_HOOK_METHODS.isGated,
  next: TOOL_HOOK_METHODS.nextCall,
  decide: TOOL_HOOK_METHODS.decide,
};
const STEP_ASKS: AskMethods<StepAsk, StepDecision> = {
  isHooked: STEP_HOOK_METHODS.isHooked,
  next: STEP_HOOK_METHODS.nextStep,
  decide: STEP_HOOK_METHODS.decide,
};

type AnswerAsk<HookAsk extends Ask, Decision> = (ask: HookAsk) => Promise<Decision>;

export class ConnectionRunHooks {
  private readonly followers = new Map<SessionId, SessionFollower>();
  private readonly toolCallDeciders = new Map<SessionId, AskDecider<ToolCallAsk, ToolDecision>>();
  private readonly stepDeciders = new Map<SessionId, AskDecider<StepAsk, StepDecision>>();

  constructor(
    private readonly engine: Engine,
    private readonly connection: ServiceClient,
  ) {}

  /** Creates a session with `hooks` registered, or leaves none and rejects. `create` gets what the hooks need from creation. */
  async createHookedSession(
    hooks: RunHooks | undefined,
    create: (setup: HookSetup) => Promise<SessionSummary>,
  ): Promise<SessionSummary> {
    const beforeTool = hooks?.beforeTool;
    const toolGate = beforeTool === undefined ? undefined : { alsoTools: beforeTool.alsoTools ?? [] };
    const created = await create({ toolGate, hasStepHook: hooks?.afterStep !== undefined });
    if (hooks === undefined) return created;
    try {
      await this.register(created.id, hooks);
    } catch (error) {
      await this.engine
        .deleteSession(created.id)
        .catch((deletionError: unknown) => logFailure(created.id, "deleting it without its hooks", deletionError));
      throw error;
    }
    return created;
  }

  /** Replaces the hooks registered here. Rejects `invalid_input` unless `beforeTool` and `afterStep` are given as at creation. */
  async attach(id: SessionId, hooks: RunHooks): Promise<void> {
    await this.requireAsCreated(id, "beforeTool", TOOL_CALL_ASKS.isHooked, hooks.beforeTool !== undefined);
    await this.requireAsCreated(id, "afterStep", STEP_ASKS.isHooked, hooks.afterStep !== undefined);
    await this.register(id, hooks);
  }

  private async requireAsCreated(
    id: SessionId,
    hook: string,
    isHookedMethod: AskMethods<Ask, unknown>["isHooked"],
    isGiven: boolean,
  ): Promise<void> {
    const isHooked = await this.isHookedSession(id, isHookedMethod);
    if (isGiven === isHooked) return;
    const creation = isHooked ? "with" : "without";
    throw new EngineError("invalid_input", `Session ${id} was created ${creation} ${hook}; attach it ${creation} one`);
  }

  private async isHookedSession(id: SessionId, isHookedMethod: AskMethods<Ask, unknown>["isHooked"]): Promise<boolean> {
    try {
      return await this.connection.call(isHookedMethod, { id });
    } catch (error) {
      // An older, still busy service without the hook's methods has no session hooked with it
      if (error instanceof EngineError && error.code === "outdated") return false;
      throw error;
    }
  }

  close(): void {
    for (const follower of this.followers.values()) follower.stop();
    this.followers.clear();
    for (const deciders of [this.toolCallDeciders, this.stepDeciders]) {
      for (const decider of deciders.values()) decider.stop();
      deciders.clear();
    }
  }

  private async register(session: SessionId, hooks: RunHooks): Promise<void> {
    this.registerDecider(this.toolCallDeciders, session, TOOL_CALL_ASKS, toolCallAnswer(hooks.beforeTool));
    this.registerDecider(this.stepDeciders, session, STEP_ASKS, stepAnswer(hooks));
    const isFollowNeeded = hooks.onRunEnd !== undefined || hooks.onUsage !== undefined;
    const current = this.followers.get(session);
    if (!isFollowNeeded) {
      current?.stop();
      this.followers.delete(session);
      return;
    }
    if (current !== undefined) return current.replaceHooks(hooks);
    const follower = new SessionFollower(this.engine, this.connection, session, hooks, () => {
      if (this.followers.get(session) === follower) this.followers.delete(session);
    });
    this.followers.set(session, follower);
    try {
      await follower.started;
    } catch (error) {
      if (this.followers.get(session) === follower) this.followers.delete(session);
      throw error;
    }
  }

  private registerDecider<HookAsk extends Ask, Decision>(
    deciders: Map<SessionId, AskDecider<HookAsk, Decision>>,
    session: SessionId,
    asks: AskMethods<HookAsk, Decision>,
    answerAsk: AnswerAsk<HookAsk, Decision> | undefined,
  ): void {
    const current = deciders.get(session);
    if (answerAsk === undefined) {
      current?.stop();
      deciders.delete(session);
      return;
    }
    if (current !== undefined) return current.replaceAnswer(answerAsk);
    const decider = new AskDecider(this.connection, session, asks, answerAsk, () => {
      if (deciders.get(session) === decider) deciders.delete(session);
    });
    deciders.set(session, decider);
  }
}

function toolCallAnswer(beforeTool: RunHooks["beforeTool"]): AnswerAsk<ToolCallAsk, ToolDecision> | undefined {
  if (beforeTool === undefined) return undefined;
  return async ({ call }) => {
    const decision = await answerOrFallback(call.session, "beforeTool", () => beforeTool.decide(call), FAILED_HOOK_DECISION);
    return decision.allow ? decision : { allow: false, reason: oneLine(decision.reason) };
  };
}

function stepAnswer(hooks: RunHooks): AnswerAsk<StepAsk, StepDecision> | undefined {
  if (hooks.afterStep === undefined) return undefined;
  return ({ step }) => answerOrFallback(step.session, "afterStep", () => hooks.afterStep!(step), FAILED_STEP_DECISION);
}

/** Decides what the service asks one session's hook, until it is stopped or the session is gone. */
class AskDecider<HookAsk extends Ask, Decision> {
  /** The request ids of the asks being decided now: the poll is not offered them again. */
  private readonly deciding = new Set<string>();
  private isStopped = false;

  constructor(
    private readonly connection: ServiceClient,
    private readonly session: SessionId,
    private readonly asks: AskMethods<HookAsk, Decision>,
    private answerAsk: AnswerAsk<HookAsk, Decision>,
    private readonly onEnded: () => void,
  ) {
    void this.poll();
  }

  replaceAnswer(answerAsk: AnswerAsk<HookAsk, Decision>): void {
    this.answerAsk = answerAsk;
  }

  stop(): void {
    if (this.isStopped) return;
    this.isStopped = true;
    this.onEnded();
  }

  private async poll(): Promise<void> {
    let failedAttempts = 0;
    let isReconnectNeeded = false;
    while (!this.isStopped) {
      try {
        if (isReconnectNeeded) {
          // Answered at once, unlike the long poll: it tells a service reached again from one that stays away.
          await this.connection.call(this.asks.isHooked, { id: this.session });
          isReconnectNeeded = false;
          failedAttempts = 0;
        }
        const query = { id: this.session, deciding: [...this.deciding] };
        const waiting = await this.connection.call(this.asks.next, query);
        failedAttempts = 0;
        if (waiting !== null && !this.isStopped) void this.decide(waiting);
      } catch (error) {
        if (this.isStopped) break;
        const isConnectionLost = error instanceof EngineError && error.code === "unavailable";
        if (!isConnectionLost || failedAttempts === MAX_RESUME_ATTEMPTS) {
          logFailedCall(this.session, "waiting for what its hooks are asked", error);
          break;
        }
        failedAttempts += 1;
        await Bun.sleep(RESUME_PAUSE_MS);
        isReconnectNeeded = true;
      }
    }
    this.stop();
  }

  /** An ask left unanswered keeps waiting in the service and is offered again. */
  private async decide(ask: HookAsk): Promise<void> {
    this.deciding.add(ask.requestId);
    try {
      await this.answer(ask);
    } catch (error) {
      if (!this.isStopped) logFailedCall(this.session, "answering what its hook was asked", error);
    } finally {
      this.deciding.delete(ask.requestId);
    }
  }

  private async answer(ask: HookAsk): Promise<void> {
    const decision = await this.answerAsk(ask);
    if (this.isStopped) return;
    await this.connection.call(this.asks.decide, { requestId: ask.requestId, decision });
  }
}

/** Calls the run end and usage hooks of one session as its turns run, until it is stopped or the session is gone. */
class SessionFollower {
  /** Resolves once the service holds the subscription; rejects when the session cannot be followed. */
  readonly started: Promise<void>;
  private events: AsyncIterator<EngineEvent> | null = null;
  /** Where the stream resumes: at the last event taken, before the first one where the subscription started. */
  private cursor: Cursor | undefined;
  private isStopped = false;

  /** Assistant item texts by item id, of each turn whose start this follower saw, until its run end is reported. */
  private readonly assistantTexts = new Map<TurnId, Map<string, string>>();
  private readonly endedTurns = new Set<TurnId>();
  private runEndReports: Promise<void> = Promise.resolve();

  /** The version of the last usage poll answered; `undefined` until the first, which is the baseline. */
  private usageVersion: string | undefined;
  private isUsagePollWanted = false;
  private isUsagePolling = false;
  private latestUsage: RunUsage | undefined;
  private isUsageCallRunning = false;

  constructor(
    private readonly engine: Engine,
    private readonly connection: ServiceClient,
    private readonly session: SessionId,
    private hooks: RunHooks,
    private readonly onEnded: () => void,
  ) {
    this.started = this.start();
    this.started.then(
      () => void this.follow(),
      () => undefined,
    );
  }

  replaceHooks(hooks: RunHooks): void {
    this.hooks = hooks;
    this.startUsagePolling();
  }

  stop(): void {
    if (this.isStopped) return;
    this.isStopped = true;
    void this.events?.return?.();
    this.onEnded();
  }

  private async start(): Promise<void> {
    try {
      await this.openEvents();
      // Answered after the service took the subscription, which this connection sent first.
      await this.engine.getSession(this.session);
    } catch (error) {
      // Not `stop`: the registration that is waiting for this start forgets the follower itself.
      this.isStopped = true;
      void this.events?.return?.();
      throw error;
    }
  }

  private async openEvents(): Promise<void> {
    this.cursor ??= await this.currentCursor();
    if (this.isStopped) return;
    this.events = this.engine.events({ session: this.session }, this.cursor)[Symbol.asyncIterator]();
  }

  /** `undefined` when an older service cannot tell it: the session is then followed from now. */
  private async currentCursor(): Promise<Cursor | undefined> {
    try {
      return await this.connection.call(SESSION_METHODS.currentCursor, { id: this.session });
    } catch (error) {
      if (error instanceof EngineError && error.code === "outdated") return undefined;
      throw error;
    }
  }

  private async follow(): Promise<void> {
    this.startUsagePolling();
    let failedAttempts = 0;
    let isReopenNeeded = false;
    let lostError: EngineError | undefined;
    while (!this.isStopped) {
      try {
        if (isReopenNeeded) {
          // A call reconnects to the current service; the events are then read on that connection.
          await this.engine.getSession(this.session);
          await this.openEvents();
          isReopenNeeded = false;
          failedAttempts = 0;
        }
        const step = await this.events!.next();
        if (step.done) break;
        failedAttempts = 0;
        this.take(step.value);
      } catch (error) {
        if (this.isStopped) break;
        if (!isResumable(error) || failedAttempts === MAX_RESUME_ATTEMPTS) {
          logFailedCall(this.session, "following its events", error);
          if (isResumable(error) && error.code === "unavailable") lostError = error;
          break;
        }
        failedAttempts += 1;
        if (error.code === "cursor_expired") this.cursor = undefined;
        else await Bun.sleep(RESUME_PAUSE_MS);
        isReopenNeeded = true;
      }
    }
    if (lostError !== undefined) await this.reportLoss(lostError);
    this.stop();
  }

  private async reportLoss(error: EngineError): Promise<void> {
    await this.runEndReports;
    if (this.isStopped) return;
    await answerOrFallback(this.session, "onFollowLost", () => this.hooks.onFollowLost?.(error), undefined);
  }

  private take(event: EngineEvent): void {
    this.cursor = event.cursor;
    switch (event.type) {
      case "turn.started":
        this.assistantTexts.set(event.turn, new Map());
        return this.startUsagePolling();
      case "item.added":
      case "item.updated":
        return this.rememberAssistantText(event.item);
      case "turn.ended": {
        this.endedTurns.add(event.turn);
        const texts = this.takeAssistantTexts(event.turn);
        this.runEndReports = this.runEndReports.then(() =>
          this.loggingFailure("handling its run end", this.reportRunEnd(event.turn, event.result, texts)),
        );
        return;
      }
      case "session.deleted":
        return this.stop();
    }
  }

  private rememberAssistantText(item: TranscriptItem): void {
    if (item.type !== "assistant") return;
    this.assistantTexts.get(item.turn)?.set(item.id, item.text);
  }

  /** The turn's assistant texts in order; `undefined` when its start was not seen. */
  private takeAssistantTexts(turn: TurnId): string[] | undefined {
    const texts = this.assistantTexts.get(turn);
    this.assistantTexts.delete(turn);
    return texts === undefined ? undefined : [...texts.values()];
  }

  private async reportRunEnd(turn: TurnId, result: TurnResult, texts: string[] | undefined): Promise<void> {
    const onRunEnd = this.hooks.onRunEnd;
    if (this.isStopped || onRunEnd === undefined) return;
    const finalText = lastNonBlank(texts ?? (await this.storedAssistantTexts(turn)));
    const runEnd: RunEnd = { session: this.session, turn, result, finalText };
    const decision = await answerOrFallback(this.session, "onRunEnd", () => onRunEnd(runEnd), RUN_END_FALLBACK);
    if (this.isStopped) return;
    switch (decision.action) {
      case "done":
        return;
      case "continue":
        return this.sendNextRun(decision.message);
      case "stop":
        return this.engine.interrupt(this.session);
    }
  }

  private async storedAssistantTexts(turn: TurnId): Promise<string[]> {
    const { items } = await this.engine.transcript(this.session);
    return items.flatMap((item) => (item.type === "assistant" && item.turn === turn ? [item.text] : []));
  }

  /** Sends `text` as the next run; queued behind a turn that started meanwhile. */
  private async sendNextRun(text: string): Promise<void> {
    const message = [{ type: "text" as const, text }];
    try {
      await this.engine.send(this.session, { message });
    } catch (error) {
      const isSessionBusy = error instanceof EngineError && error.conflict === "running";
      if (!isSessionBusy) throw error;
      await this.engine.send(this.session, { message, delivery: "queue" });
    }
  }

  private startUsagePolling(): void {
    if (this.hooks.onUsage === undefined || this.isStopped) return;
    this.isUsagePollWanted = true;
    if (!this.isUsagePolling) void this.pollUsage();
  }

  /** Polls until no turn runs; a failed poll ends it until the next turn starts. */
  private async pollUsage(): Promise<void> {
    this.isUsagePolling = true;
    try {
      while (this.isUsagePollWanted && !this.isStopped) {
        this.isUsagePollWanted = false;
        await this.pollWhileTurnRuns();
      }
    } catch (error) {
      if (!this.isStopped) logFailedCall(this.session, "polling its usage", error);
    } finally {
      this.isUsagePolling = false;
    }
  }

  private async pollWhileTurnRuns(): Promise<void> {
    while (!this.isStopped && this.hooks.onUsage !== undefined) {
      const query = { id: this.session, after: this.usageVersion };
      const poll = await this.connection.call(RUN_USAGE_METHODS.next, query);
      const isBaseline = this.usageVersion === undefined;
      const isNewReport = !isBaseline && poll.version !== this.usageVersion && poll.report !== null;
      this.usageVersion = poll.version;
      if (isNewReport) this.offerUsage(poll.report!);
      if (!poll.isTurnRunning) return;
    }
  }

  private offerUsage(report: RunUsageReport): void {
    this.latestUsage = { session: this.session, ...report };
    if (!this.isUsageCallRunning) void this.deliverUsage();
  }

  /** Calls `onUsage` with the latest update, one call at a time, until none is left. */
  private async deliverUsage(): Promise<void> {
    this.isUsageCallRunning = true;
    try {
      while (this.latestUsage !== undefined && !this.isStopped) {
        const usage = this.latestUsage;
        this.latestUsage = undefined;
        const onUsage = this.hooks.onUsage;
        if (onUsage === undefined) return;
        await this.loggingFailure("handling its usage", this.deliverUsageTo(onUsage, usage));
      }
    } finally {
      this.isUsageCallRunning = false;
    }
  }

  private async deliverUsageTo(onUsage: NonNullable<RunHooks["onUsage"]>, usage: RunUsage): Promise<void> {
    const isContextUsageDeclared = this.engine.capabilities.has("contextUsage");
    const windowTokens = isContextUsageDeclared ? (await this.engine.contextUsage(this.session)).windowTokens : null;
    const context = { ...usage.context, windowTokens };
    const decision = await answerOrFallback(this.session, "onUsage", () => onUsage({ ...usage, context }), USAGE_FALLBACK);
    const isRunActive = !this.endedTurns.has(usage.turn);
    if (decision === "stop" && isRunActive && !this.isStopped) await this.engine.interrupt(this.session);
  }

  /** For an action no caller waits for. */
  private async loggingFailure(what: string, action: Promise<void>): Promise<void> {
    try {
      await action;
    } catch (error) {
      if (!this.isStopped) logFailedCall(this.session, what, error);
    }
  }
}

function isResumable(error: unknown): error is EngineError {
  return error instanceof EngineError && (error.code === "unavailable" || error.code === "cursor_expired");
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function lastNonBlank(texts: string[]): string | null {
  return texts.findLast((text) => text.trim() !== "") ?? null;
}

/** The hook's answer; one that throws counts as `fallback`. */
async function answerOrFallback<Answer>(
  session: SessionId,
  hookName: keyof RunHooks,
  hook: () => Awaitable<Answer>,
  fallback: Answer,
): Promise<Answer> {
  try {
    return await hook();
  } catch (error) {
    logFailure(session, `its ${hookName} hook`, error);
    return fallback;
  }
}

/** Logs a failed call to the service, except `not_found`: the session, or what its hook was asked, is gone by then. */
function logFailedCall(session: SessionId, what: string, error: unknown): void {
  const isGone = error instanceof EngineError && error.code === "not_found";
  if (!isGone) logFailure(session, what, error);
}

function logFailure(session: SessionId, what: string, error: unknown): void {
  console.error(`Pi session ${session}: ${what} failed:`, error);
}

// Run hooks of one Pi engine connection (contract `pi-engine-internals`, "Hooks"): `createSession`'s `hooks` and
// `attachHooks`, run client-side on this connection, ended by `close` or the session's deletion.
// - A hooked session has one follower: its event stream (`turn.started`, items, `turn.ended`) and, with `onUsage`,
//   a long poll of the service's `runUsage.next` (`service/runUsage.ts`) while a turn runs. Registering resolves once
//   the service holds the subscription, so no run end after that is missed; earlier ones are not reported
// - The stream resumes from its last cursor when the connection to the service is lost (the service was replaced or
//   restarted), so a run end in between is still reported; a `cursor_expired` resumes from now. It gives up after
//   `MAX_RESUME_ATTEMPTS` failures in a row, or when the session is gone
// - `onRunEnd`: one call per `turn.ended`, in order, one at a time; `result` is the event's (what `awaitTurn`
//   answers), `finalText` the turn's last non-blank assistant item: from the events when this follower saw the turn
//   start, else from the transcript. `continue` sends the message, queued behind a turn that started meanwhile;
//   `stop` interrupts, which drops every pending message and stops a follow-up that started from the queue
// - `onUsage`: calls never overlap and coalesce to the latest update; updates from before the registration are not
//   reported. `context` holds the update's used tokens (the run's latest message, also one still streaming), and
//   the window `contextUsage` answers where the capability is declared, else none. `stop` interrupts the run unless
//   this follower saw it end
// - A throwing hook counts as its neutral answer (`done`, `continue`); a failing follow-up action (send, interrupt, a
//   poll) is dropped, since no caller waits for it. A turn that never reached its Pi process has no `turn.ended`, so
//   no run end
// - `beforeTool` rejects `unsupported` / `toolHooks` before any session exists; `attachHooks` with it rejects
//   `invalid_input`, since no session here is created with it (specification-140 adds it here)
// Created per connection by `engine.ts`, which hands it the engine itself: every follow-up goes through the engine's
// own operations.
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
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageDecision,
} from "harness-bridge";

import type { ServiceClient } from "./client";
import { RUN_USAGE_METHODS, type RunUsagePoll, type RunUsageQuery, type RunUsageReport } from "./service/runUsage";

const RUN_END_FALLBACK: RunEndDecision = { action: "done" };
const USAGE_FALLBACK: UsageDecision = "continue";
const MAX_RESUME_ATTEMPTS = 5;
const RESUME_PAUSE_MS = 200;

export class ConnectionRunHooks {
  private readonly followers = new Map<SessionId, SessionFollower>();

  constructor(
    private readonly engine: Engine,
    private readonly connection: ServiceClient,
  ) {}

  /** Creates a session through `create` with `hooks` registered on this connection; refuses them before `create`. */
  async createHookedSession(
    hooks: RunHooks | undefined,
    create: () => Promise<SessionSummary>,
  ): Promise<SessionSummary> {
    if (hooks?.beforeTool !== undefined) {
      throw new EngineError("unsupported", 'The Pi engine does not support this: requires capability "toolHooks"', "toolHooks");
    }
    const created = await create();
    if (hooks !== undefined) await this.register(created.id, hooks);
    return created;
  }

  /** Registers `hooks` for the session on this connection, replacing an earlier registration. */
  async attach(id: SessionId, hooks: RunHooks): Promise<void> {
    await this.engine.getSession(id);
    if (hooks.beforeTool !== undefined) {
      throw new EngineError("invalid_input", `Session ${id} was created without beforeTool; attach it without one`);
    }
    await this.register(id, hooks);
  }

  /** Ends every hook of this connection. */
  close(): void {
    for (const follower of this.followers.values()) follower.stop();
    this.followers.clear();
  }

  private async register(session: SessionId, hooks: RunHooks): Promise<void> {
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
}

/** Follows one hooked session's events and running turns and calls its hooks; see the header. */
class SessionFollower {
  /** Resolves once the service holds the subscription; rejects when the session cannot be followed. */
  readonly started: Promise<void>;
  private events: AsyncIterator<EngineEvent> | null = null;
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
      this.openEvents();
      // Answered after the service took the subscription, which this connection sent first.
      await this.engine.getSession(this.session);
    } catch (error) {
      // Not `stop`: the registration that is waiting for this start forgets the follower itself.
      this.isStopped = true;
      void this.events?.return?.();
      throw error;
    }
  }

  private openEvents(): void {
    this.events = this.engine.events({ session: this.session }, this.cursor)[Symbol.asyncIterator]();
  }

  private async follow(): Promise<void> {
    this.startUsagePolling();
    let failedAttempts = 0;
    let isReopenNeeded = false;
    while (!this.isStopped) {
      try {
        if (isReopenNeeded) {
          // A call reconnects to the current service; the events are then read on that connection.
          await this.engine.getSession(this.session);
          this.openEvents();
          isReopenNeeded = false;
        }
        const step = await this.events!.next();
        if (step.done) break;
        failedAttempts = 0;
        this.take(step.value);
      } catch (error) {
        if (this.isStopped || !isResumable(error) || failedAttempts === MAX_RESUME_ATTEMPTS) break;
        failedAttempts += 1;
        if (error.code === "cursor_expired") this.cursor = undefined;
        else await Bun.sleep(RESUME_PAUSE_MS);
        isReopenNeeded = true;
      }
    }
    this.stop();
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
        this.runEndReports = this.runEndReports.then(() => ignoringFailure(this.reportRunEnd(event.turn, event.result, texts)));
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

  /** The turn's assistant texts in item order, forgotten here; `undefined` when its start was not seen. */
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
    const decision = await answerOrFallback(() => onRunEnd(runEnd), RUN_END_FALLBACK);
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

  /** Polls the service's usage of the session's running turn, unless a poll runs already. */
  private startUsagePolling(): void {
    if (this.hooks.onUsage === undefined || this.isStopped) return;
    this.isUsagePollWanted = true;
    if (!this.isUsagePolling) void this.pollUsage();
  }

  /** Polls until no turn runs, again for every start asked for meanwhile; a failed poll ends it until the next. */
  private async pollUsage(): Promise<void> {
    this.isUsagePolling = true;
    try {
      while (this.isUsagePollWanted && !this.isStopped) {
        this.isUsagePollWanted = false;
        await this.pollWhileTurnRuns();
      }
    } catch {
      return;
    } finally {
      this.isUsagePolling = false;
    }
  }

  private async pollWhileTurnRuns(): Promise<void> {
    while (!this.isStopped && this.hooks.onUsage !== undefined) {
      const query: RunUsageQuery = { id: this.session, after: this.usageVersion };
      const poll = await this.connection.call<RunUsagePoll>(RUN_USAGE_METHODS.next, query);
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

  /** Calls `onUsage` with the latest update until none is left; one call at a time. */
  private async deliverUsage(): Promise<void> {
    this.isUsageCallRunning = true;
    try {
      while (this.latestUsage !== undefined && !this.isStopped) {
        const usage = this.latestUsage;
        this.latestUsage = undefined;
        const onUsage = this.hooks.onUsage;
        if (onUsage === undefined) return;
        await ignoringFailure(this.deliverUsageTo(onUsage, usage));
      }
    } finally {
      this.isUsageCallRunning = false;
    }
  }

  private async deliverUsageTo(onUsage: NonNullable<RunHooks["onUsage"]>, usage: RunUsage): Promise<void> {
    const isContextUsageDeclared = this.engine.capabilities.has("contextUsage");
    const windowTokens = isContextUsageDeclared ? (await this.engine.contextUsage(this.session)).windowTokens : null;
    const context = { ...usage.context, windowTokens };
    const decision = await answerOrFallback(() => onUsage({ ...usage, context }), USAGE_FALLBACK);
    const isRunActive = !this.endedTurns.has(usage.turn);
    if (decision === "stop" && isRunActive && !this.isStopped) await this.engine.interrupt(this.session);
  }
}

function isResumable(error: unknown): error is EngineError {
  return error instanceof EngineError && (error.code === "unavailable" || error.code === "cursor_expired");
}

function lastNonBlank(texts: string[]): string | null {
  return texts.findLast((text) => text.trim() !== "") ?? null;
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

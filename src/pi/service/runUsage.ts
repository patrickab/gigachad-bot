// Operation group of a running turn's live usage, which the client's `onUsage` hook (`../runHooks.ts`) long-polls.
// No `Engine` operation answers it and no event carries it, so it declares no capability.
// - `runUsage.next` `{ id, after? }` answers `RunUsagePoll`: at once when the session's usage version differs from
//   `after` (or no turn runs), else once it changes, the turn ends, the service stops or `LONG_POLL_MS` passed. So a
//   call never stays open on an idle session, and one whose client closed its connection ends within that bound
// - A version is `<service epoch>:<count>`: a version of an earlier service always differs from the current one
// - A usage update: Pi's live `message_update.usage` of the open assistant message, an assistant `message_end`, or
//   the `message_end` of a tool result message carrying `usage` (what a codemode script used); the run's usage is the
//   turn's ended assistant and tool result messages plus the open one's live usage. Never read: `message_start` and
//   `tool_execution_end.result.usage`, which hold parts of the tool result's usage, so it counts once. Pi 1.11 sends
//   the partial message's usage (coding-agent src/modes/json-event.ts:58): zero until the provider reports, then the
//   reported values until the message ends, never reset (ai src/api/anthropic-messages.ts:1005), so a context once
//   named stays above zero while the message streams. A partial message's own
//   `usage` and `stopReason` say nothing (the fake's partials carry final values) and are never read. An update
//   that leaves the run's usage as it was is no update
// - The latest report outlives its turn, so a client that polls after the turn ended still gets the turn's last
//   update; the next turn's first update replaces it
// - `context` is the context size the latest assistant message's usage stands for, counted as `contextUsage`
//   counts it (so already while the session's first message streams), the window unknown: the client adds it
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; builds on `sessions.ts` (running turns, turn ends, new live
// sessions) and `liveSession.ts` (Pi's events in order, the active turn).
import { randomUUID } from "node:crypto";

import type { ContextUsage, SessionId, TurnId, TurnUsage } from "harness-bridge";

import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import type { PiAssistantMessage, PiToolResultMessage, PiUsage } from "../sessionFile";
import { addUsage, contextTokensOf } from "../transcriptItems";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

export const RUN_USAGE_METHODS = { next: "runUsage.next" } as const;

/** `after`: the version of the last answer the caller read; without it the call answers at once. */
export type RunUsageQuery = { id: SessionId; after?: string };

/** The latest usage update of a session's turns. */
export type RunUsageReport = { turn: TurnId; run: TurnUsage; context: ContextUsage };

export type RunUsagePoll = {
  version: string;
  /** `null` until a turn of the session made an update in this service. */
  report: RunUsageReport | null;
  isTurnRunning: boolean;
};

const LONG_POLL_MS = 10_000;

/** One session's usage: the turn it sums, its sums and the callers waiting for the next change. */
type SessionUsage = {
  version: string;
  report: RunUsageReport | null;
  turnKey: string | null;
  endedMessagesUsage: TurnUsage;
  openMessageUsage: PiUsage | null;
  latestMessageUsage: PiUsage | null;
  wakeWaiters: (() => void)[];
};

const runUsageGroup: OperationGroup = {
  capabilities: [],
  methods: Object.values(RUN_USAGE_METHODS),
  register: ({ service, sessions }) => {
    const runUsage = new RunUsage(service, sessions);
    service.registerMethod(RUN_USAGE_METHODS.next, (input: RunUsageQuery) => runUsage.next(input));
  },
};

export default runUsageGroup;

class RunUsage {
  private readonly epoch = randomUUID();
  private updateCount = 0;
  private readonly usageBySession = new Map<SessionId, SessionUsage>();

  constructor(
    service: ServiceApi,
    private readonly sessions: Sessions,
  ) {
    sessions.onLiveSessionStarted((live) => live.observe((event) => this.takePiEvent(live, event)));
    sessions.onTurnEnded((id) => this.wake(this.usageOf(id)));
    sessions.onSessionDeleted((id) => this.usageBySession.delete(id));
    service.onStop(() => {
      for (const usage of this.usageBySession.values()) this.wake(usage);
    });
  }

  async next(query: RunUsageQuery): Promise<RunUsagePoll> {
    await this.sessions.getSession(query.id);
    const usage = this.usageOf(query.id);
    const isWaitNeeded = query.after === usage.version && this.isTurnRunning(query.id);
    if (isWaitNeeded) await this.nextChange(usage);
    return { version: usage.version, report: usage.report, isTurnRunning: this.isTurnRunning(query.id) };
  }

  private isTurnRunning(id: SessionId): boolean {
    return this.sessions.runningTurnOf(id) !== undefined;
  }

  private nextChange(usage: SessionUsage): Promise<void> {
    const changed = Promise.withResolvers<void>();
    usage.wakeWaiters.push(changed.resolve);
    const timeout = setTimeout(changed.resolve, LONG_POLL_MS);
    return changed.promise.finally(() => {
      clearTimeout(timeout);
      usage.wakeWaiters = usage.wakeWaiters.filter((wake) => wake !== changed.resolve);
    });
  }

  private takePiEvent(live: LiveSession, event: PiRecord): void {
    const turnKey = live.activeTurnKey;
    if (turnKey === null) return;
    const usage = this.usageOf(live.id);
    if (usage.turnKey !== turnKey) startTurn(usage, turnKey);
    const runBefore = runUsageOf(usage);
    if (event.type === "message_update" && isPiUsage(event.usage)) {
      usage.openMessageUsage = event.usage;
      usage.latestMessageUsage = event.usage;
    } else if (event.type === "message_end" && isAssistantMessage(event.message)) {
      addUsage(usage.endedMessagesUsage, event.message.usage);
      usage.openMessageUsage = null;
      usage.latestMessageUsage = event.message.usage;
    } else if (event.type === "message_end" && isToolResultWithUsage(event.message)) {
      addUsage(usage.endedMessagesUsage, event.message.usage);
    } else {
      return;
    }
    const run = runUsageOf(usage);
    if (Bun.deepEquals(run, runBefore)) return;
    this.updateCount += 1;
    usage.version = this.versionOf(this.updateCount);
    usage.report = { turn: encodeTurnId(live.id, turnKey), run, context: contextOf(usage.latestMessageUsage) };
    this.wake(usage);
  }

  private wake(usage: SessionUsage): void {
    for (const wake of usage.wakeWaiters.splice(0)) wake();
  }

  private usageOf(id: SessionId): SessionUsage {
    const known = this.usageBySession.get(id);
    if (known !== undefined) return known;
    const created: SessionUsage = {
      version: this.versionOf(0),
      report: null,
      turnKey: null,
      endedMessagesUsage: emptyUsage(),
      openMessageUsage: null,
      latestMessageUsage: null,
      wakeWaiters: [],
    };
    this.usageBySession.set(id, created);
    return created;
  }

  private versionOf(count: number): string {
    return `${this.epoch}:${count}`;
  }
}

function startTurn(usage: SessionUsage, turnKey: string): void {
  usage.turnKey = turnKey;
  usage.endedMessagesUsage = emptyUsage();
  usage.openMessageUsage = null;
  usage.latestMessageUsage = null;
}

function runUsageOf(usage: SessionUsage): TurnUsage {
  const run = { ...usage.endedMessagesUsage };
  if (usage.openMessageUsage !== null) addUsage(run, usage.openMessageUsage);
  return run;
}

function contextOf(messageUsage: PiUsage | null): ContextUsage {
  const usedTokens = messageUsage === null ? 0 : contextTokensOf(messageUsage);
  return { usedTokens, windowTokens: null };
}

function emptyUsage(): TurnUsage {
  return { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null };
}

function isPiUsage(value: unknown): value is PiUsage {
  return typeof value === "object" && value !== null && typeof (value as Partial<PiUsage>).input === "number";
}

function isAssistantMessage(value: unknown): value is PiAssistantMessage {
  const message = value as Partial<PiAssistantMessage> | null;
  return message?.role === "assistant" && isPiUsage(message.usage);
}

function isToolResultWithUsage(value: unknown): value is PiToolResultMessage & { usage: PiUsage } {
  const message = value as Partial<PiToolResultMessage> | null;
  return message?.role === "toolResult" && isPiUsage(message.usage);
}

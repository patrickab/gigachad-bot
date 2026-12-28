// The usage of a session's running turn, answered to a long poll as soon as it changes. The latest turn's usage stays
// readable after its end.
import { randomUUID } from "node:crypto";

import type { ContextUsage, SessionId, TurnUsage } from "harness-bridge";

import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import type { PiAssistantMessage, PiToolResultMessage, PiUsage } from "../sessionFile";
import { addUsage, contextTokensOf } from "../transcriptItems";
import {
  OPERATIONS,
  RUN_USAGE_METHODS,
  type RunUsagePoll,
  type RunUsageQuery,
  type RunUsageReport,
} from "../wire/operations";
import type { LiveSession } from "./liveSession";
import { LongPollWaiters } from "./longPoll";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

type SessionUsage = {
  version: string;
  report: RunUsageReport | null;
  turnKey: string | null;
  endedMessagesUsage: TurnUsage;
  openMessageUsage: PiUsage | null;
  latestMessageUsage: PiUsage | null;
  pollWaiters: LongPollWaiters;
};

const runUsageGroup: OperationGroup = {
  ...OPERATIONS.runUsage,
  register: ({ service, sessions }) => {
    const runUsage = new RunUsage(service, sessions);
    service.registerMethod(RUN_USAGE_METHODS.next, (input) => runUsage.next(input));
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
    sessions.onTurnEnded((id) => this.usageOf(id).pollWaiters.wakeAll());
    sessions.onSessionDeleted((id) => this.usageBySession.delete(id));
    service.onStop(() => {
      for (const usage of this.usageBySession.values()) usage.pollWaiters.wakeAll();
    });
  }

  async next(query: RunUsageQuery): Promise<RunUsagePoll> {
    await this.sessions.getSession(query.id);
    const usage = this.usageOf(query.id);
    const isWaitNeeded = query.after === usage.version && this.isTurnRunning(query.id);
    if (isWaitNeeded) await usage.pollWaiters.wait();
    return { version: usage.version, report: usage.report, isTurnRunning: this.isTurnRunning(query.id) };
  }

  private isTurnRunning(id: SessionId): boolean {
    return this.sessions.runningTurnOf(id) !== undefined;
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
      // `tool_execution_end` carries part of this usage again and must not be counted.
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
    usage.pollWaiters.wakeAll();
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
      pollWaiters: new LongPollWaiters(),
    };
    this.usageBySession.set(id, created);
    return created;
  }

  /** Differs from every version an earlier service answered. */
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
  // The client knows the window and adds it.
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

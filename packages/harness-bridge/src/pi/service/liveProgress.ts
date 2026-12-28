// The live events of a running session: what it does right now, and the output so far of the tool calls it runs. Also
// samples what every session with a Pi process is doing for the performance records.
import type { SessionActivity, SessionId } from "harness-bridge";
import { recordSamples } from "perf";

import type { PiRecord } from "../piProcess";
import { OPERATIONS } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";

export const OUTPUT_TAIL_CHARS = 8_000;
const OUTPUT_INTERVAL_MS = 250;

type WithoutSince<Activity> = Activity extends unknown ? Omit<Activity, "since"> : never;
type ActivityKind = WithoutSince<SessionActivity>;
/** `timer` runs until the call's next output may go out; `heldBack` is the latest one until then. */
type RunningOutput = { timer: ReturnType<typeof setTimeout> | null; heldBack: string | null };

const liveProgress: OperationGroup = {
  ...OPERATIONS.liveProgress,
  register: ({ service, sessions }) => {
    const progressBySession = new Map<SessionId, SessionProgress>();
    sessions.onLiveSessionStarted((live) => {
      const progress = new SessionProgress(service, live);
      progressBySession.set(live.id, progress);
      live.observe((event) => progress.take(event));
      live.onExit(() => progress.end());
    });
    sessions.onTurnEnded((id) => progressBySession.get(id)?.end());
    sessions.onSessionDeleted((id) => progressBySession.delete(id));
    recordSamples("sample.agents", "pi-service", () => ({
      agents: [...progressBySession.values()].flatMap((progress) => progress.agentSample()),
    }));
  },
};

export default liveProgress;

class SessionProgress {
  private activity: ActivityKind | null = null;
  /** When each running call began, by call id, oldest first. */
  private readonly runningCalls = new Map<string, string>();
  /** Of the running calls, and of ended ones until their result message. */
  private readonly outputs = new Map<string, RunningOutput>();

  constructor(
    private readonly service: ServiceApi,
    private readonly live: LiveSession,
  ) {}

  take(event: PiRecord): void {
    switch (event.type) {
      case "agent_start":
      case "turn_start":
      case "auto_retry_end":
        return this.show({ kind: "waiting" });
      case "message_update":
        return this.takeDelta(event.assistantMessageEvent as { type: string; toolName?: string });
      case "tool_execution_start":
        this.runningCalls.set(String(event.toolCallId), new Date().toISOString());
        this.outputs.set(String(event.toolCallId), { timer: null, heldBack: null });
        return this.showTools();
      case "tool_execution_update":
        return this.takeOutput(String(event.toolCallId), textOf(event.partialResult));
      case "tool_execution_end":
        this.runningCalls.delete(String(event.toolCallId));
        // A nested call gets no result message.
        if (event.parentToolCallId !== undefined) this.endOutput(String(event.toolCallId));
        return this.showTools();
      case "message_end": {
        const message = event.message as { role: string; toolCallId?: string };
        if (message.role === "toolResult") this.endOutput(String(message.toolCallId));
        return;
      }
      case "auto_retry_start":
        return this.show({
          kind: "retrying",
          attempt: Number(event.attempt),
          maxAttempts: Number(event.maxAttempts),
          retryAt: new Date(Date.now() + Number(event.delayMs)).toISOString(),
          error: String(event.errorMessage),
        });
      case "compaction_start":
        return this.show({ kind: "compacting" });
      case "compaction_end":
        return this.live.activeTurnKey === null ? this.end() : this.show({ kind: "waiting" });
    }
  }

  /** Empty once the session's Pi process is gone. */
  agentSample(): { id: SessionId; state: ActivityKind["kind"] | "idle" }[] {
    if (!this.live.isAlive) return [];
    return [{ id: this.live.id, state: this.activity?.kind ?? "idle" }];
  }

  end(): void {
    for (const { timer } of this.outputs.values()) if (timer !== null) clearTimeout(timer);
    this.outputs.clear();
    this.runningCalls.clear();
    this.activity = null;
    this.service.clearLive(this.live.id);
  }

  private takeDelta(delta: { type: string; toolName?: string }): void {
    if (delta.type.startsWith("thinking")) return this.show({ kind: "thinking" });
    if (delta.type.startsWith("text")) return this.show({ kind: "writing" });
    if (delta.type === "toolcall_start") this.show({ kind: "calling", name: String(delta.toolName) });
  }

  private showTools(): void {
    const callIds = [...this.runningCalls.keys()];
    const startedAt = Object.fromEntries(this.runningCalls);
    this.show(callIds.length > 0 ? { kind: "tools", callIds, startedAt } : { kind: "waiting" });
  }

  private show(activity: ActivityKind): void {
    if (JSON.stringify(activity) === JSON.stringify(this.activity)) return;
    this.activity = activity;
    this.service.publishLive(this.live.id, {
      type: "activity",
      activity: { ...activity, since: new Date().toISOString() } as SessionActivity,
    });
  }

  private takeOutput(callId: string, output: string): void {
    const running = this.outputs.get(callId);
    if (running === undefined || output === "") return;
    if (running.timer !== null) {
      running.heldBack = output;
      return;
    }
    this.service.publishLive(this.live.id, { type: "tool.output", callId, output: output.slice(-OUTPUT_TAIL_CHARS) });
    running.timer = setTimeout(() => {
      const { heldBack } = running;
      running.timer = null;
      running.heldBack = null;
      if (heldBack !== null) this.takeOutput(callId, heldBack);
    }, OUTPUT_INTERVAL_MS);
  }

  private endOutput(callId: string): void {
    const timer = this.outputs.get(callId)?.timer;
    if (timer) clearTimeout(timer);
    this.outputs.delete(callId);
    this.service.publishLive(this.live.id, { type: "tool.output", callId, output: null });
  }
}

function textOf(partialResult: unknown): string {
  const content = (partialResult as { content?: unknown } | undefined)?.content;
  if (!Array.isArray(content)) return "";
  const parts = content as { type: string; text?: string }[];
  return parts.flatMap((part) => (part.type === "text" && part.text !== undefined ? [part.text] : [])).join("\n");
}

// Operation group of the live events (capability `liveProgress`, contract `LiveEvent`): what a running session does right
// now, and the output so far of the tool calls it runs. Reads Pi's events, stores nothing.
// - About every 10 s a `sample.agents` record (`perf`) names each session whose Pi process runs, with the kind of its
//   activity, `idle` without one
// - Activity: one value per change of kind, so a streamed text gives one event, not one per delta
// - A compaction of an idle session (`/compact`) is an activity too, which ends with it
// - Tool output: Pi's `partialResult` replaces the one before (its bash tool sends the output's end). It goes out cut to
//   `OUTPUT_TAIL_CHARS` and at most every `OUTPUT_INTERVAL_MS` per call, the latest one when the interval is over
// - A call's output stands until its result message: Pi sends those of parallel calls only once all of them ended. A nested
//   call (`parentToolCallId`) has no such message, its output goes with its end
// - A turn's end and the process's exit end every value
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
/** The output of a running call: the timer until the next one may go out, and the latest one held back meanwhile. */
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
  /** The calls whose output may still show: the running ones, and the ended ones without a result message yet. */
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

  /** The session's entry in an agents sample; none once its Pi process is gone. */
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

/** The text parts of a tool result Pi reports while the tool runs. */
function textOf(partialResult: unknown): string {
  const content = (partialResult as { content?: unknown } | undefined)?.content;
  if (!Array.isArray(content)) return "";
  const parts = content as { type: string; text?: string }[];
  return parts.flatMap((part) => (part.type === "text" && part.text !== undefined ? [part.text] : [])).join("\n");
}

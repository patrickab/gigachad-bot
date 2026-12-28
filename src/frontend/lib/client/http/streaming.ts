// Decodes the events of a chat stream and keeps a message's tool calls in step with them.
import type { SSEEvent } from "./sse"
import type { Message, ToolCallProgress, ToolCallRecord, ToolCallResult, ToolCallStarted, Usage } from "@/lib/domain/types"

type ToolCallEvent =
  | { kind: "tool_call"; started: ToolCallStarted }
  | { kind: "tool_progress"; progress: ToolCallProgress }
  | { kind: "tool_result"; result: ToolCallResult }

type ChatStreamEvent =
  | ToolCallEvent
  | { kind: "token"; text: string }
  | { kind: "usage"; usage: Usage }
  | { kind: "done" }
  | { kind: "error"; message: string }

/** Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON. */
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null {
  switch (event.event) {
    case "token":
      return { kind: "token", text: event.data }
    case "tool_call":
      return { kind: "tool_call", started: JSON.parse(event.data) as ToolCallStarted }
    case "tool_result":
      return { kind: "tool_result", result: JSON.parse(event.data) as ToolCallResult }
    case "tool_progress":
      return { kind: "tool_progress", progress: JSON.parse(event.data) as ToolCallProgress }
    case "usage":
      return { kind: "usage", usage: JSON.parse(event.data) as Usage }
    case "done":
      return { kind: "done" }
    case "error":
      return { kind: "error", message: event.data }
    default:
      return null
  }
}

function withToolCallStarted(
  calls: ToolCallRecord[] | undefined,
  started: ToolCallStarted,
): ToolCallRecord[] {
  return [...(calls ?? []), { ...started, status: "running" }]
}

function withToolCallResult(
  calls: ToolCallRecord[] | undefined,
  result: ToolCallResult,
): ToolCallRecord[] {
  return (calls ?? []).map((call) =>
    call.id === result.id ? { ...call, ...result, status: result.error ? "error" : "done" } : call
  )
}

function withToolCallProgress(
  calls: ToolCallRecord[] | undefined,
  progress: ToolCallProgress,
): ToolCallRecord[] {
  return (calls ?? []).map((call) => call.id === progress.id ? { ...call, stages: progress.stages } : call)
}

/** Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped. */
export function applyToolCallEvent(msg: Message, event: ToolCallEvent): void {
  switch (event.kind) {
    case "tool_call":
      msg.tool_calls = withToolCallStarted(msg.tool_calls, event.started)
      break
    case "tool_result":
      msg.tool_calls = withToolCallResult(msg.tool_calls, event.result)
      break
    case "tool_progress":
      msg.tool_calls = withToolCallProgress(msg.tool_calls, event.progress)
      break
  }
}

/** Ends the tool calls of `msg` that still run as failed with `reason`, in place. */
export function settleRunningToolCalls(msg: Message, reason: string): void {
  const calls = msg.tool_calls
  if (!calls?.some((call) => call.status === "running")) return
  // Stage timestamps are in seconds
  const now = Date.now() / 1_000
  msg.tool_calls = calls.map((call) =>
    call.status === "running"
      ? {
          ...call,
          status: "error",
          summary: reason,
          error: reason,
          stages: call.stages?.map((stage) => stage.status === "running"
            ? { ...stage, status: "error", duration: Math.max(stage.duration, now - stage.started_at) }
            : stage),
        }
      : call
  )
}


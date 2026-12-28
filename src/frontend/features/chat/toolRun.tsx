// Turns a chat's tool call record into what Pi's tool row reads: call, run and stage timeline.
"use client"

import type { ReactNode } from "react"
import { Loader2 } from "lucide-react"
import type { ToolCall, ToolRun } from "@/features/conversation/tools/types"
import type { ToolCallRecord } from "@/lib/domain/types"
import { useNowMs } from "@/hooks/useNowMs"

/** `run.result.details` holds the full record. */
export interface ChatToolRun {
  call: ToolCall
  run: ToolRun
  stages: ReactNode
}

// Streaming replaces a record whose call changed and keeps the others, so a settled call keeps its run
const adapted = new WeakMap<ToolCallRecord, ChatToolRun>()

export function chatToolRun(record: ToolCallRecord): ChatToolRun {
  let built = adapted.get(record)
  if (!built) {
    // A legacy saved record has no status: it keeps its summary
    const text = record.status === "error" ? record.error || record.summary || "" : record.status === "running" ? "" : record.detail?.text || record.summary || ""
    built = {
      call: { type: "toolCall", id: record.id, name: record.name, arguments: record.arguments },
      run: {
        running: record.status === "running",
        isError: record.status === "error",
        result: { content: text ? [{ type: "text", text }] : [], details: record },
      },
      stages: record.stages?.length ? <ChatToolStages stages={record.stages} /> : undefined,
    }
    adapted.set(record, built)
  }
  return built
}

type Stage = NonNullable<ToolCallRecord["stages"]>[number]

/** A running stage ticks from `started_at` (epoch seconds), never below the server-reported duration. */
function stageDuration(stage: Stage, now: number): string {
  const seconds = stage.status === "running" ? Math.max(stage.duration, now / 1_000 - stage.started_at) : stage.duration
  return `${seconds.toFixed(1)}s`
}

function ChatToolStages({ stages }: { stages: Stage[] }) {
  // Re-render at 10 Hz only while a stage runs so its timer ticks.
  const now = useNowMs(100, stages.some((stage) => stage.status === "running"))
  return stages.map((stage) => (
    <span key={stage.id} className="flex shrink-0 items-center gap-1.5">
      {stage.status === "running" && <Loader2 className="h-3 w-3 animate-spin text-ink-faint" aria-hidden="true" />}
      <span className="tabular-nums text-ink-faint">{stageDuration(stage, now)}</span>
      <span className={stage.status === "running" ? "text-ink" : stage.status === "error" ? "text-danger" : "text-ink-muted"}>
        {stage.status === "error" ? "Failed" : stage.label}
      </span>
    </span>
  ))
}

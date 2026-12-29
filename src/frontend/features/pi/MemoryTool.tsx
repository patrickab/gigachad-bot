// The transcript's rows of the user memory tools: what was read, saved or changed in one line; opened, the changes and the result.
// Importing this module registers them.
"use client"

import { Brain } from "lucide-react"
import { RowFigures } from "@/features/conversation/tools/RowFigures"
import { ToolRowFrame } from "@/features/conversation/tools/ToolRowFrame"
import { isRecord } from "@/lib/utils"
import { ResultDisclosure, RowDetails } from "./FactoryTool"
import { registerToolRenderer } from "./renderers"

/** How Pi names the tools of gigachad's own MCP server. */
const TOOL_PREFIX = "mcp__gigachad__"

interface MemoryCall {
  summary: string
  /** One line per saved or changed fact. */
  changes: string[]
}

const text = (value: unknown): string => (typeof value === "string" ? value : "")
const joined = (...parts: string[]): string => parts.filter(Boolean).join(" · ")

function changeLine(change: Record<string, unknown>): string {
  const target = change.to === undefined ? text(change.topic) : `${text(change.topic)} → ${text(change.to)}`
  return joined(text(change.op), target, text(change.text) || text(change.descriptor))
}

/** Each answers null for arguments it cannot read, whose call then shows as any other tool's. */
const MEMORY_CALLS: Record<string, (args: Record<string, unknown>) => MemoryCall | null> = {
  memory_tree: ({ path }) => ({ summary: joined("topics", text(path)), changes: [] }),
  memory_read: ({ topics }) => (Array.isArray(topics) ? { summary: joined("read", topics.map(text).join(", ")), changes: [] } : null),
  memory_remember: ({ fact, topic }) => (text(fact) ? { summary: joined("saved", text(topic) || "inbox"), changes: [text(fact)] } : null),
  memory_edit: ({ ops }) => {
    if (!Array.isArray(ops) || ops.length === 0 || !ops.every(isRecord)) return null
    const topics = [...new Set(ops.map((op) => text(op.topic)))].join(", ")
    return { summary: joined(`${ops.length} change${ops.length === 1 ? "" : "s"}`, topics), changes: ops.map(changeLine) }
  },
}

for (const [tool, readCall] of Object.entries(MEMORY_CALLS)) {
  registerToolRenderer(`${TOOL_PREFIX}${tool}`, (call, run, next) => {
    const memoryCall = isRecord(call.arguments) ? readCall(call.arguments) : null
    if (memoryCall === null) return next()
    return (
      <ToolRowFrame run={run} icon={Brain} name="memory" preview={memoryCall.summary} trailing={<RowFigures run={run} />}>
        <RowDetails>
          {memoryCall.changes.map((change, index) => <p key={index} className="m-0 break-words text-ink-muted">{change}</p>)}
          <ResultDisclosure run={run} />
        </RowDetails>
      </ToolRowFrame>
    )
  })
}

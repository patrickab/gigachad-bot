import { describe, expect, it } from "vitest"
import type { ThreadItem, ThreadStatus, Transcript } from "@/features/threads/types"
import { currentRows, rowsFromThreadItems } from "../subagents"
import type { ToolRun } from "../types"

const transcript = (items: ThreadItem[], status: ThreadStatus = "idle"): Transcript => ({ items, streaming: null, status, dialog: null })

const user = (itemId: string): ThreadItem => ({ kind: "user", itemId, text: "go", images: [], contextLabels: [] })
const subagent = (itemId: string, childThreadId: string, label: string): ThreadItem => ({ kind: "subagent", itemId, childThreadId, label, status: null })

const asyncLines = [`PI_SUBAGENT_ASYNC_JSON:${JSON.stringify({ runs: [
  { id: "run1", label: "reviewer", agent: "reviewer", state: "running", startedAt: 1000, activity: { currentTool: "read" } },
  { id: "run2", label: "scout", agent: "scout", state: "complete", startedAt: 5, endedAt: 9 },
] })}`]

const finishedDetails = { mode: "single", results: [{ index: 0, agent: "worker", task: "Fix", exitCode: 0, usage: { input: 3, output: 4, cost: 0.5 }, finalOutput: "fixed" }] }
const failedDetails = { mode: "single", results: [{ index: 0, agent: "critic", task: "Judge", exitCode: 1, error: "boom" }] }

const toolCall = (callId: string, details?: unknown, isError = false): ThreadItem => ({
  kind: "toolCall", itemId: `item-${callId}`, callId, toolName: "subagent", args: {},
  ...(details !== undefined && { result: { content: JSON.stringify({ content: [], details }), isError, images: [] } }),
})

describe("rowsFromThreadItems", () => {
  it("counts a subagent item running while its turn runs and done after", () => {
    const items = [user("u1"), subagent("s1", "child-1", "earlier"), user("u2"), subagent("s2", "child-2", "explorer")]
    expect(rowsFromThreadItems(transcript(items, "running"))).toEqual([
      { id: "child-1", agent: "earlier", status: "done" },
      { id: "child-2", agent: "explorer", status: "running" },
    ])
    expect(rowsFromThreadItems(transcript(items, "idle")).map((row) => row.status)).toEqual(["done", "done"])
  })

  it("gives the Pi RPC rows for the async widget and subagent tool calls", () => {
    const items: ThreadItem[] = [
      { kind: "harness", itemId: "w0", harness: "pi", type: "widget/subagent-async", payload: { lines: ["stale"] } },
      { kind: "harness", itemId: "w1", harness: "pi", type: "widget/subagent-async", payload: { key: "subagent-async", lines: asyncLines } },
      toolCall("running"),
      toolCall("finished", finishedDetails),
      toolCall("failed", failedDetails, true),
      { kind: "toolCall", itemId: "other", callId: "other", toolName: "read", args: {}, result: { content: JSON.stringify({ details: finishedDetails }), isError: false, images: [] } },
    ]
    const runs: Record<string, ToolRun> = {
      running: { running: true, isError: false },
      finished: { running: false, isError: false, result: { content: [], details: finishedDetails } },
      failed: { running: false, isError: true, result: { content: [], details: failedDetails } },
    }
    const rows = rowsFromThreadItems(transcript(items, "running"))
    expect(rows).toEqual(currentRows(runs, { "subagent-async": asyncLines }))
    expect(rows.map((row) => [row.agent, row.status])).toEqual([["reviewer", "running"], ["scout", "done"], ["worker", "done"], ["critic", "failed"]])
  })

})

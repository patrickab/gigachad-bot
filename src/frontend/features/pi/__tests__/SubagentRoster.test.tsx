// Tests of a thread's subagents: the rows read from Pi's widget, tool calls and thread items, their merging, and the roster shown.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { SubagentRoster } from "../SubagentRoster"
import {
  dismissFinished, dismissRows, EMPTY_ROSTER, mergeRoster, rowsFromAsyncWidget, rowsFromThreadItems, rowsFromToolDetails,
  type SubagentRow,
} from "../subagents"
import type { ThreadItem, ThreadStatus, Transcript } from "@/lib/client"

afterEach(cleanup)

const rows: SubagentRow[] = [
  { id: "a", agent: "scout", task: "Map the repo", status: "running", tool: "grep", tokens: 12_300, cost: 0.05, durationMs: 4000 },
  { id: "b", agent: "worker", task: "Fix it", status: "done", output: "Fixed the bug" },
  { id: "c", agent: "bg", status: "failed", inspect: { asyncId: "run", childId: "c" } },
]

function renderRoster(overrides: Partial<Parameters<typeof SubagentRoster>[0]> = {}) {
  const props = { rows, onDismiss: vi.fn(), onClear: vi.fn(), inspect: vi.fn().mockResolvedValue({ requestId: "r", task: "Full task", finalOutput: "Background output" }), ...overrides }
  render(<SubagentRoster {...props} />)
  return props
}

describe("SubagentRoster", () => {
  it("opens a foreground child's reported output without inspecting", () => {
    const { inspect } = renderRoster()
    fireEvent.click(screen.getByRole("button", { name: /^Done worker/ }))
    expect(screen.getByLabelText("worker output").textContent).toContain("Fixed the bug")
    expect(inspect).not.toHaveBeenCalled()
  })

  it("opens a background child's task and output through inspect", async () => {
    const { inspect } = renderRoster()
    fireEvent.click(screen.getByRole("button", { name: /^Failed bg/ }))
    await waitFor(() => expect(screen.getByLabelText("bg output").textContent).toContain("Background output"))
    expect(screen.getByLabelText("bg output").textContent).toContain("Full task")
    expect(inspect).toHaveBeenCalledWith(rows[2])
  })
})

const snapshot = (runs: unknown[]) => [`PI_SUBAGENT_ASYNC_JSON:${JSON.stringify({ kind: "pi-subagents.async-status-snapshot", version: 1, runs })}`]

describe("rowsFromAsyncWidget", () => {
  it("makes one row per background child, with its tool and times", () => {
    const rows = rowsFromAsyncWidget(snapshot([
      { id: "run1", kind: "subagent", label: "reviewer", state: "running", startedAt: 1000, progressText: "Reading the diff", activity: { currentTool: "read" }, agent: "reviewer" },
      { id: "wf", kind: "workflow", label: "wf", state: "complete", children: [
        { id: "s0", kind: "step", label: "scout", agent: "scout", state: "complete", startedAt: 5, endedAt: 9 },
        { id: "h", kind: "host-step", label: "gate", state: "complete" },
        { id: "s1", kind: "step", label: "worker", state: "failed" },
      ] },
    ]))
    expect(rows).toEqual([
      { id: "async:run1:", agent: "reviewer", task: "Reading the diff", status: "running", tool: "read", startedAt: 1000, endedAt: undefined, inspect: { asyncId: "run1" } },
      { id: "async:wf:s0", agent: "scout", task: undefined, status: "done", tool: undefined, startedAt: 5, endedAt: 9, inspect: { asyncId: "wf", childId: "s0" } },
      { id: "async:wf:s1", agent: "worker", task: undefined, status: "failed", tool: undefined, startedAt: undefined, endedAt: undefined, inspect: { asyncId: "wf", childId: "s1" } },
    ])
  })

  it("ignores missing, foreign or malformed widget lines", () => {
    expect(rowsFromAsyncWidget(undefined)).toEqual([])
    expect(rowsFromAsyncWidget(["other"])).toEqual([])
    expect(rowsFromAsyncWidget(["PI_SUBAGENT_ASYNC_JSON:{nope"])).toEqual([])
  })
})

describe("rowsFromToolDetails", () => {
  it("reads live progress of a running foreground call", () => {
    const rows = rowsFromToolDetails("call1", { mode: "parallel", progress: [
      { index: 0, agent: "scout", task: "Map the repo", status: "running", currentTool: "grep", tokens: 12_345, durationMs: 4000, recentOutput: ["a", "b"] },
      { index: 1, agent: "worker", task: "Fix it", status: "pending" },
    ] }, true)
    expect(rows).toMatchObject([
      { id: "fg:call1:0", agent: "scout", status: "running", tool: "grep", tokens: 12_345, durationMs: 4000, output: "a\nb" },
      { id: "fg:call1:1", agent: "worker", status: "queued" },
    ])
  })

  it("reads tokens, cost and output of finished children, a failed one fails", () => {
    const rows = rowsFromToolDetails("call2", { mode: "chain", results: [
      { index: 0, agent: "scout", task: "t", exitCode: 0, usage: { input: 1000, output: 500, cost: 0.0312 }, finalOutput: "found" },
      { index: 1, agent: "worker", task: "u", exitCode: 1, error: "boom", usage: { input: 1, output: 1, cost: 0 } },
      { index: 2, agent: "late", task: "v", exitCode: 0, interrupted: true },
    ] }, false)
    expect(rows).toMatchObject([
      { agent: "scout", status: "done", tokens: 1500, cost: 0.0312, output: "found" },
      { agent: "worker", status: "failed", output: "boom" },
      { agent: "late", status: "stopped" },
    ])
  })

  it("ignores management and unrelated details", () => {
    expect(rowsFromToolDetails("c", { mode: "management", results: [{ agent: "x" }] }, false)).toEqual([])
    expect(rowsFromToolDetails("c", { files: [] }, false)).toEqual([])
    expect(rowsFromToolDetails("c", undefined, false)).toEqual([])
  })
})

const row = (id: string, status: SubagentRow["status"]): SubagentRow => ({ id, agent: id, status })

describe("merging the roster", () => {
  it("updates rows in place, keeps finished ones and counts a vanished active child as done", () => {
    let roster = mergeRoster(EMPTY_ROSTER, [row("a", "running"), row("b", "done")])
    roster = mergeRoster(roster, [row("a", "done"), row("c", "running")])
    expect(roster.rows.map((entry) => [entry.id, entry.status])).toEqual([["a", "done"], ["b", "done"], ["c", "running"]])
    roster = mergeRoster(roster, [], 99)
    expect(roster.rows.find((entry) => entry.id === "c")).toMatchObject({ status: "done", endedAt: 99 })
  })

  it("keeps dismissed children out even when the source still reports them", () => {
    let roster = mergeRoster(EMPTY_ROSTER, [row("a", "done"), row("b", "running")])
    roster = dismissRows(roster, ["a"])
    roster = mergeRoster(roster, [row("a", "done"), row("b", "running")])
    expect(roster.rows.map((entry) => entry.id)).toEqual(["b"])
  })

  it("dismisses only the finished rows", () => {
    const roster = dismissFinished(mergeRoster(EMPTY_ROSTER, [row("a", "done"), row("b", "running"), row("c", "failed")]))
    expect(roster.rows.map((entry) => entry.id)).toEqual(["b"])
    expect([...roster.dismissed].sort()).toEqual(["a", "c"])
  })
})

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
    const rows = rowsFromThreadItems(transcript(items, "running"))
    expect(rows).toEqual([
      ...rowsFromAsyncWidget(asyncLines),
      ...rowsFromToolDetails("running", undefined, true),
      ...rowsFromToolDetails("finished", finishedDetails, false),
      ...rowsFromToolDetails("failed", failedDetails, false),
    ])
    expect(rows.map((row) => [row.agent, row.status])).toEqual([["reviewer", "running"], ["scout", "done"], ["worker", "done"], ["critic", "failed"]])
  })
})

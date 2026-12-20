import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest"
import { cleanup, renderHook, waitFor } from "@testing-library/react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { TranscriptItem } from "@/lib/domain/threads"
import { parseContextUsage } from "../contextUsage"
import { useThreadContextBreakdown } from "../useThreadContextBreakdown"
import { backend, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

const AT = "2026-01-01T00:00:00Z"

const BREAKDOWN = {
  model: "anthropic/claude-opus-5-5",
  contextWindow: 1_000,
  usedTokens: 400,
  compaction: { enabled: true, reserveTokens: 100 },
  categories: [
    { id: "system", label: "System", group: "prompt", chars: 100, images: 0, items: [{ name: "rules", chars: 100 }] },
    { id: "toolResults", label: "Tool results", group: "conversation", chars: 900, images: 2 },
  ],
}

/** The lines the `context-usage` extension publishes on its widget, as the Pi tab read them from the session's widgets. */
const widgetLines = (breakdown: object) => [JSON.stringify({ type: "context_usage", version: 1, breakdown })]

/** A `setWidget` of the extension as the engine sends it: a `pi.widget/context_usage` tool item. */
function widgetItems(id: string, lines: string[]): TranscriptItem[] {
  return [
    { id: `${id}-call`, turn: "turn-1", at: AT, type: "tool_call", callId: id, name: "pi.widget/context_usage", input: { key: "context_usage", lines, placement: "aboveEditor" } },
    { id: `${id}-result`, turn: "turn-1", at: AT, type: "tool_result", callId: id, output: "", isError: false },
  ]
}

/** The hook's answer once the thread's items are read. */
async function breakdownOf(threadId: string) {
  const { result } = renderHook(() => ({
    breakdown: useThreadContextBreakdown(threadId),
    isLoaded: useThreadSelector(threadId, (state) => state.isLoaded && state.summary !== null),
  }))
  socket()
  await waitFor(() => expect(result.current.isLoaded).toBe(true))
  return result.current.breakdown
}

describe("useThreadContextBreakdown", () => {
  beforeAll(() => installFakeThreadBackend())
  beforeEach(() => resetFakeThreadBackend())
  afterEach(() => cleanup())

  it("gives the breakdown of the latest context_usage widget, as the Pi tab showed it", async () => {
    const latest = widgetLines({ ...BREAKDOWN, usedTokens: 500 })
    backend.threads.set("pi-1", {
      summary: threadSummary("pi-1"),
      items: [userItem("u1", "turn-1", "go"), ...widgetItems("w1", widgetLines(BREAKDOWN)), ...widgetItems("w2", latest)],
    })

    const breakdown = await breakdownOf("pi-1")

    expect(breakdown).toEqual(parseContextUsage(latest))
    expect(breakdown?.usedTokens).toBe(500)
  })

  it("is null for another harness, even with the same widget items", async () => {
    backend.threads.set("codex-1", {
      summary: threadSummary("codex-1", { harness: "codex", model: { harness: "codex", model: "gpt", thinking: null } }),
      items: widgetItems("w1", widgetLines(BREAKDOWN)),
    })

    expect(await breakdownOf("codex-1")).toBeNull()
  })

  it("is null for a Pi thread without the widget", async () => {
    backend.threads.set("pi-2", { summary: threadSummary("pi-2"), items: [userItem("u1", "turn-1", "go")] })

    expect(await breakdownOf("pi-2")).toBeNull()
  })
})

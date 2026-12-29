// Tests of the context breakdown of a thread: which harnesses it is read for and when it is read again.
import { beforeAll, beforeEach, describe, expect, it } from "vitest"
import { renderHook, waitFor } from "@testing-library/react"
import { useThreadCapabilities, useThreadSelector } from "@/features/threads/useThread"
import type { ContextBreakdown, Harness } from "@/lib/domain/threads"
import { useThreadContextBreakdown } from "../useThreadContextBreakdown"
import { backend, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import { threadSummary, userItem } from "@/__tests__/threadFixtures"

const harness = (id: string, capabilities: string[]): Harness => ({ id, label: id, capabilities, available: true, models: [] } as Harness)

const breakdown = (usedTokens: number): ContextBreakdown => ({
  usedTokens,
  windowTokens: 1_000,
  systemPrompt: { tokens: 40, estimated: false },
  contextFiles: [],
  builtinTools: { tokens: 60, estimated: true },
  mcpServers: [],
  conversation: { tokens: usedTokens - 100, estimated: false },
})

/** The hook's answers on `threadId`, once its items and its harness's capabilities are read. */
async function renderBreakdown(threadId: string) {
  const hook = renderHook(() => ({
    breakdown: useThreadContextBreakdown(threadId),
    isLoaded: useThreadSelector(threadId, (state) => state.isLoaded && state.summary !== null),
    capabilityCount: useThreadCapabilities(threadId).size,
  }))
  socket()
  await waitFor(() => expect(hook.result.current.isLoaded && hook.result.current.capabilityCount > 0).toBe(true))
  return hook.result
}

const breakdownReads = (threadId: string) => backend.requests.filter((request) => request.path === `/threads/${threadId}/context-breakdown`)

describe("useThreadContextBreakdown", () => {
  beforeAll(() => {
    installFakeThreadBackend()
    backend.harnesses = [harness("pi-bare", ["contextUsage"]), harness("claude", ["contextUsage", "steer"]), harness("codex", ["steer"])]
  })
  beforeEach(() => resetFakeThreadBackend())

  it.each(["pi-bare", "claude"])("gives a %s thread the fetched breakdown and reads it again after a turn ends", async (harnessId) => {
    const threadId = `${harnessId}-1`
    const summary = threadSummary(threadId, { harness: harnessId, model: { harness: harnessId, model: "m", thinking: null } })
    backend.threads.set(threadId, { summary, items: [userItem("u1", "turn-1", "go")], contextBreakdown: breakdown(400) })

    const result = await renderBreakdown(threadId)
    await waitFor(() => expect(result.current.breakdown).toEqual(breakdown(400)))

    backend.threads.get(threadId)!.contextBreakdown = breakdown(700)
    socket().emit(threadId, { type: "turn.ended", turn: "turn-1", result: { status: "completed", usage: null } })

    await waitFor(() => expect(result.current.breakdown).toEqual(breakdown(700)))
  })

  it("is null for a harness without contextUsage, which it never asks", async () => {
    const summary = threadSummary("codex-1", { harness: "codex", model: { harness: "codex", model: "gpt", thinking: null } })
    backend.threads.set("codex-1", { summary, items: [userItem("u1", "turn-1", "go")], contextBreakdown: breakdown(400) })

    const result = await renderBreakdown("codex-1")

    expect(result.current.breakdown).toBeNull()
    expect(breakdownReads("codex-1")).toEqual([])
  })
})

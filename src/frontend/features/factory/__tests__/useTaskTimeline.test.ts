// Tests of a task's history with the timeline read and the notice socket faked: its grouping by round, and when it is read on.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import { NOTICE_REST_MS, type FactoryTopic } from "@/lib/client"
import type { FactoryTimeline, FactoryTimelineData, FactoryTimelineEntry, FactoryTimelineKind } from "@/lib/domain/factory"

const core = vi.hoisted(() => ({ timeline: vi.fn<(id: string, since: number) => Promise<FactoryTimeline>>() }))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    if (action !== "tasks.timeline") throw new Error(`unexpected ${action}`)
    return core.timeline(params.id as string, params.since as number)
  }),
}))

vi.mock("@/lib/client/api", () => api)

import { groupTimeline, useTaskTimeline } from "@/features/factory/useTaskTimeline"
import { sendNotice, stubNoticeSocket } from "@/__tests__/fakeNoticeSocket"

const USAGE = { input: 10, output: 5, cacheRead: 3, cacheWrite: 2, cost: 0.25 }

function entry<Kind extends FactoryTimelineKind>(kind: Kind, data: FactoryTimelineData[Kind]): FactoryTimelineEntry {
  return { at: "2025-01-01T00:00:00Z", kind, data } as FactoryTimelineEntry
}

const gate = (round: number, exitCode: number) =>
  entry("gate", { round, phase: "gates", argv: [`gates-${round}`], exitCode, killed: false, durationMs: 1200, outputTail: exitCode ? "boom" : "" })

const ENTRIES: FactoryTimelineEntry[] = [
  entry("task", { title: "T", request: "R", settings: { branch: "master", maxRounds: 3 }, branch: "factory/t", mainBranch: "master", baseSha: "abc", agents: { coder: { tier: "small", model: "m", thinking: null } } }),
  entry("round", { round: 1, trigger: "start" }),
  entry("state", { state: "running", round: 1, reason: "start" }),
  gate(1, 1),
  entry("round", { round: 2, trigger: "gates" }),
  entry("state", { state: "running", round: 2, reason: "gates" }),
  gate(2, 0),
  entry("review", { round: 2, status: "ok", approved: true, findings: [], model: "haiku", usage: USAGE, wallMs: 4000 }),
  entry("state", { state: "merging", round: 2, reason: "approved" }),
  entry("merge", { ok: true, commit: "0123456789abcdef", error: "", depsSynced: false }),
  entry("state", { state: "done", round: 2, reason: "merged" }),
]

function stepName(step: FactoryTimelineEntry): string {
  if (step.kind === "gate") return step.data.argv[0]
  return step.kind
}

beforeEach(() => {
  core.timeline.mockReset()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("groupTimeline", () => {
  it("groups gates, reviews and the merge under their round with its trigger and newest state", () => {
    const { rounds, review } = groupTimeline(ENTRIES)

    expect(rounds.map((round) => [round.round, round.trigger, round.state?.state, round.steps.map(stepName)])).toEqual([
      [1, "start", "running", ["gates-1"]],
      [2, "gates", "done", ["gates-2", "review", "merge"]],
    ])
    expect(review.cost).toBe(0.25)
  })

  it("sums the usage of every review as the core counts it: uncached input", () => {
    const review = (round: number) => entry("review", { round, status: "ok", approved: false, findings: [], model: "haiku", usage: USAGE, wallMs: 1 })
    expect(groupTimeline([review(1), review(2)]).review).toEqual({ input: 2 * USAGE.input, output: 2 * USAGE.output, cost: 0.5 })
  })

  it.each([
    {
      name: "each coder and user message in the newest round, in order",
      entries: [
        entry("round", { round: 1, trigger: "start" }),
        entry("coder", { text: "Looking." }),
        entry("coder", { text: "Done." }),
        entry("user", { text: "Also the README." }),
        entry("round", { round: 2, trigger: "message" }),
        entry("coder", { text: "Fixed." }),
      ],
      messagesPerRound: [
        [1, ["coder: Looking.", "coder: Done.", "user: Also the README."]],
        [2, ["coder: Fixed."]],
      ],
    },
    {
      name: "the coder's question and its answer in the round they continue",
      entries: [
        entry("round", { round: 1, trigger: "start" }),
        entry("question", { text: "Keep the old flag?" }),
        entry("state", { state: "waiting_answer", round: 1, reason: "question" }),
        entry("user", { text: "Drop it." }),
        entry("coder", { text: "Dropped." }),
      ],
      messagesPerRound: [[1, ["question: Keep the old flag?", "user: Drop it.", "coder: Dropped."]]],
    },
  ])("puts $name", ({ entries, messagesPerRound }) => {
    const { rounds } = groupTimeline(entries)
    expect(rounds.map((round) => [round.round, round.messages.map((message) => `${message.kind}: ${message.data.text}`)])).toEqual(messagesPerRound)
  })

  it("keeps a step whose round entry was not read, without a trigger", () => {
    expect(groupTimeline([gate(3, 0)]).rounds).toEqual([{ round: 3, trigger: null, steps: [gate(3, 0)], messages: [], state: null }])
  })
})

describe("useTaskTimeline", () => {
  const MINUTES_MS = 5 * 60_000
  /** The task's stored timeline; the cursor is the count of entries read. */
  let stored: FactoryTimelineEntry[] = []

  const readStored = async (_id: string, since: number): Promise<FactoryTimeline> => ({ entries: stored.slice(since), next: stored.length })
  const advance = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
  /** A notice that arrives when no read rests any more. */
  const notify = async (topics: FactoryTopic[] = ["session:s1"]) => {
    await advance(NOTICE_REST_MS)
    act(() => sendNotice(topics))
    await advance(0)
  }
  const setPageVisibility = async (state: DocumentVisibilityState) => {
    vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
    act(() => { document.dispatchEvent(new Event("visibilitychange")) })
    await advance(0)
  }
  const mountTimeline = async ({ sessionId = "s1", running = false } = {}) => {
    const hook = renderHook((props: { sessionId: string; running: boolean }) => useTaskTimeline("t1", props.sessionId, props.running), {
      initialProps: { sessionId, running },
    })
    await advance(0)
    return hook
  }

  beforeEach(() => {
    vi.useFakeTimers()
    stubNoticeSocket()
    stored = ENTRIES.slice(0, 4)
    core.timeline.mockImplementation(readStored)
  })

  it("reads all once, then on from the cursor on a notice of its session and not on one of another", async () => {
    const hook = await mountTimeline()
    expect(core.timeline.mock.calls).toEqual([["t1", 0]])
    expect(hook.result.current.entries).toEqual(ENTRIES.slice(0, 4))

    stored = ENTRIES.slice(0, 7)
    await notify(["session:s2", "task:t1"])
    expect(core.timeline).toHaveBeenCalledTimes(1)

    await notify()
    expect(core.timeline.mock.calls.slice(1)).toEqual([["t1", 4]])
    expect(hook.result.current.entries).toEqual(ENTRIES.slice(0, 7))
  })

  it("shows no entry twice when notices arrive during a read", async () => {
    const firstAnswer = Promise.withResolvers<FactoryTimeline>()
    core.timeline.mockReturnValueOnce(firstAnswer.promise)
    const hook = await mountTimeline()
    await notify()
    await notify()
    expect(core.timeline).toHaveBeenCalledTimes(1)

    firstAnswer.resolve({ entries: ENTRIES.slice(0, 2), next: 2 })
    await advance(NOTICE_REST_MS)
    expect(core.timeline.mock.calls).toEqual([["t1", 0], ["t1", 2]])
    expect(hook.result.current.entries).toEqual(ENTRIES.slice(0, 4))
  })

  it("reads a running agent without notices only at the fallback, and a finished one never", async () => {
    const hook = await mountTimeline({ running: true })
    await advance(RUNNING_FALLBACK_MS - 1)
    expect(core.timeline).toHaveBeenCalledTimes(1)
    await advance(1)
    expect(core.timeline).toHaveBeenCalledTimes(2)

    hook.rerender({ sessionId: "s1", running: false })
    await advance(MINUTES_MS)
    expect(core.timeline).toHaveBeenCalledTimes(2)
  })

  it("shows the last entries of an agent that just ended", async () => {
    const hook = await mountTimeline({ running: true })
    hook.rerender({ sessionId: "s1", running: false })
    stored = ENTRIES
    await notify()
    expect(hook.result.current.entries).toEqual(ENTRIES)
  })

  it("reads once without a session id and follows the id that becomes known later", async () => {
    const hook = await mountTimeline({ sessionId: "" })
    await notify()
    expect(core.timeline).toHaveBeenCalledTimes(1)

    hook.rerender({ sessionId: "s1", running: false })
    await advance(NOTICE_REST_MS)
    expect(core.timeline).toHaveBeenCalledTimes(2)
    stored = ENTRIES
    await notify()
    expect(core.timeline).toHaveBeenCalledTimes(3)
    expect(hook.result.current.entries).toEqual(ENTRIES)
  })

  it("reads nothing while the page is hidden and once when it shows again", async () => {
    const hook = await mountTimeline({ running: true })
    await setPageVisibility("hidden")
    stored = ENTRIES
    await notify()
    await advance(MINUTES_MS)
    expect(core.timeline).toHaveBeenCalledTimes(1)

    await setPageVisibility("visible")
    expect(core.timeline).toHaveBeenCalledTimes(2)
    expect(hook.result.current.entries).toEqual(ENTRIES)
  })

  it("keeps the entries and reports a failed read, the next read clears the error", async () => {
    const hook = await mountTimeline()
    core.timeline.mockRejectedValueOnce(new Error("genai-host is down"))
    await notify()
    expect(hook.result.current.error).toBe("genai-host is down")
    expect(hook.result.current.entries).toHaveLength(4)

    await notify()
    expect(hook.result.current.error).toBe("")
    expect(core.timeline).toHaveBeenLastCalledWith("t1", 4)
  })
})

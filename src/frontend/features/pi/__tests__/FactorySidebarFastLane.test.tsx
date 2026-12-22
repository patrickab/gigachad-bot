// Tests of the Plans tab's fast-lane cards: the captured tasks.list read through FactorySidebar's brainstorm, sections, label, agent window.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
vi.mock("@/lib/client/api", () => ({ ...api, ApiError: class extends Error {} }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))

import { CAPTURED_TASKS_LIST } from "../../../lib/domain/__tests__/tasksListCaptured"
import { AgentWindowContext } from "../agentWindow"
import { FactoryBrainstorm } from "../FactorySidebar"

const [RUNNING, DONE] = CAPTURED_TASKS_LIST.tasks
const NOW = new Date("2026-12-16T12:00:00.000Z")
const renderBrainstorm = (openAgentWindow = vi.fn()) => render(
  <AgentWindowContext.Provider value={openAgentWindow}>
    <FactoryBrainstorm brainstormRef={{ repo: "/git/repo", store: "repo/brainstorm" }} origin={null} scrollerRef={{ current: null }} />
  </AgentWindowContext.Provider>,
)
const answerWith = (tasks: unknown[]) => api.callFactory.mockImplementation(async (action: string) => {
  if (action === "tasks.list") return { tasks }
  return ANSWER_SAMPLES["brainstorm.get"]
})

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW })
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe("fast-lane cards in the Plans tab", () => {
  it("lists a running task under Building with its label, state, cost and coder, which opens the agent window", async () => {
    const openAgentWindow = vi.fn()
    answerWith([RUNNING])
    renderBrainstorm(openAgentWindow)

    const card = await screen.findByRole("group", { name: RUNNING.title })
    expect(within(screen.getByRole("region", { name: "Building" })).getByRole("group", { name: RUNNING.title })).toBe(card)
    expect(card).toHaveTextContent("fast lane")
    expect(card).toHaveTextContent("running")
    fireEvent.click(within(card).getByRole("button", { name: /coder/ }))
    expect(openAgentWindow).toHaveBeenCalledWith(RUNNING.contextHandles.coder)
  })

  it("leaves a waiting task's question out of its card and Decide, and lists a merged one under Landed", async () => {
    const waiting = { ...RUNNING, id: "w1", title: "Waits", state: "waiting_answer", question: "Which branch?" }
    const merged = { ...DONE, at: "2026-12-15T10:00:00.000Z" }
    answerWith([waiting, merged])
    renderBrainstorm()

    const waitingCard = await screen.findByRole("group", { name: "Waits" })
    expect(waitingCard).not.toHaveTextContent("Which branch?")
    expect(within(waitingCard).queryByRole("button", { name: "Question waits · Decide" })).toBeNull()
    expect(screen.queryByRole("button", { name: /Which branch\?/ })).toBeNull()
    const landed = screen.getByRole("region", { name: "Landed" })
    fireEvent.click(within(landed).getByRole("button", { name: /Landed/ }))
    expect(within(landed).getByRole("group", { name: DONE.title })).toBeInTheDocument()
  })

  it("leaves out a landed task older than 7 days", async () => {
    answerWith([RUNNING, DONE])
    renderBrainstorm()

    await screen.findByRole("group", { name: RUNNING.title })
    expect(screen.queryByRole("group", { name: DONE.title })).toBeNull()
  })
})

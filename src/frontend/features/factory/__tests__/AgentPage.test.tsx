import { useState } from "react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { AgentRow, ListedTask, OrchestratorView } from "agent-factory/answers"
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import type { FactoryWaveDetail, FactoryWaveList, FactoryWaveReview } from "@/lib/domain/factory"
import type { FactoryScout } from "@/features/factory/factoryDetail"
import { factoryTask, factoryWave, waveTask } from "./factoryTask"

const WAVES_SAMPLE = ANSWER_SAMPLES["waves.list"]
const [SAMPLE_ROW] = WAVES_SAMPLE.agents.rows

/** What the factory holds; each case sets the parts it is about. */
const core = vi.hoisted(() => ({
  tasks: [] as ListedTask[],
  waveList: null as FactoryWaveList | null,
  waveDetail: null as { wave: FactoryWaveDetail; agents: AgentRow[] } | null,
  scout: null as (FactoryScout & { caller: { kind: string; id: string | null }; plan: string | null }) | null,
}))
const api = vi.hoisted(() => ({
  fetchLegacySessionItems: vi.fn(async () => ({ items: [], complete: true })),
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    if (action === "tasks.list") return { tasks: core.tasks.filter((task) => task.repo === params.repo) }
    if (action === "tasks.timeline") return { entries: [], next: 0 }
    if (action === "waves.list") return { ...core.waveList, waveRows: core.waveList?.waves }
    if (action === "waves.get") return core.waveDetail
    if (action === "plans.get") return { ...ANSWER_SAMPLES["plans.get"], plan: params.plan }
    if (action === "scouts.get") return { scout: core.scout }
    if (action !== "tasks.get") throw new Error(`unexpected ${action}`)
    const task = core.tasks.find((one) => one.id === params.id)
    if (!task) throw new Error(`factory: not found: task ${params.id as string}`)
    return { ...task, lastMessage: `last words of ${task.id}` }
  }),
}))

vi.mock("@/lib/client/api", () => api)
const changes = vi.hoisted(() => ({ listeners: new Map<() => unknown, readonly string[] | undefined>() }))
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => unknown, topics?: readonly string[]) => {
    changes.listeners.set(listener, topics)
    return () => { changes.listeners.delete(listener) }
  },
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

import { AgentPage } from "@/features/factory/AgentPage"
import { agentView, openAgent } from "@/features/factory/snapAgentView"
import { frontTab } from "@/components/ui/snap-view/content"
import { closeView, openViews, showBeside } from "@/components/ui/snap-view/openViews"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"

/** An agent row of the published sample as `id`, without sessions unless given. */
const agentRow = (id: string, fields: Partial<AgentRow> = {}): AgentRow => {
  const [type] = id.split(":") as [AgentRow["type"]]
  return { ...SAMPLE_ROW, id, type, sessionIds: [], ...fields }
}

const waveList = (fields: Partial<FactoryWaveList>): FactoryWaveList => ({ ...WAVES_SAMPLE, waves: [], orchestrators: [], ...fields, agents: { ...WAVES_SAMPLE.agents, ...fields.agents } })

const review = (sessionId: string | null, at: string): FactoryWaveReview => ({
  round: 1, at, sessionId, agent: { tier: "small", model: "m", thinking: null }, verdict: "approved", status: "", findings: [],
  usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0 }, wallMs: 0,
})

const ORCHESTRATOR: OrchestratorView = {
  wave: "w1", tag: "team/w1", plan: "team/plan", agent: null, usage: null, context: null, time: 0, doing: null,
  contracts: [{ name: "api", op: { op: "write_doc" } }], tasks: [], questions: [],
}

/** Each handle form with the factory it meets, what its overview shows, and the session ids it offers. */
const CASES: { name: string; handle: string; arrange: () => void; overview: RegExp; sessionIds: string[] }[] = [
  {
    name: "a coder of a wave: the task's brief, its row's sessions",
    handle: "coder:t1",
    arrange: () => {
      core.tasks = [factoryTask("t1", { repo: "/git/a", wave: "w1", title: "Brief window" })]
      core.waveList = waveList({
        waves: [factoryWave("w1", { repo: "/git/a", tasks: [waveTask("types", { taskId: "t1" })] })],
        agents: { ...WAVES_SAMPLE.agents, rows: [agentRow("coder:t1", { task: "t1", sessionIds: ["s-old", "s-new"] })] },
      })
    },
    overview: /## Brief/,
    sessionIds: ["s-old", "s-new"],
  },
  {
    name: "a documenter outside a wave: the task's own session",
    handle: "documenter:t2",
    arrange: () => { core.tasks = [factoryTask("t2", { repo: "/git/b" })]; core.waveList = waveList({}) },
    overview: /## Brief/,
    sessionIds: ["s-t2"],
  },
  {
    name: "a coder of a finished task: the last message tasks.get answers as the final one",
    handle: "coder:t3",
    arrange: () => { core.tasks = [factoryTask("t3", { repo: "/git/c", state: "done", running: false })]; core.waveList = waveList({}) },
    overview: /## Final message\s+last words of t3/,
    sessionIds: ["s-t3"],
  },
  {
    name: "an orchestrator whose row names no session: its detail only",
    handle: "orchestrator:w1",
    arrange: () => { core.waveList = waveList({ orchestrators: [ORCHESTRATOR], agents: { ...WAVES_SAMPLE.agents, rows: [agentRow("orchestrator:w1")] } }) },
    overview: /## Contracts/,
    sessionIds: [],
  },
  {
    name: "a reviewer: its row's sessions",
    handle: "reviewer:w1",
    arrange: () => {
      const wave: FactoryWaveDetail = {
        ...factoryWave("w1"), tasks: [], contracts: [],
        taskReviews: [{ ...review("r-1", "2026-01-01T00:00:00Z"), key: "types", taskId: "t1" }],
        reviews: [review("r-2", "2026-01-02T00:00:00Z"), review(null, "2026-01-03T00:00:00Z")],
      }
      core.waveDetail = { wave, agents: [agentRow("reviewer:w1", { sessionIds: ["r-1", "r-2"] })] }
    },
    overview: /## Task reviews/,
    sessionIds: ["r-1", "r-2"],
  },
  {
    name: "an architect: its plan, its row's session",
    handle: "architect:team/plan",
    arrange: () => { core.waveList = waveList({ agents: { ...WAVES_SAMPLE.agents, rows: [agentRow("architect:team/plan", { sessionIds: ["a-1"] })] } }) },
    overview: /stage: /,
    sessionIds: ["a-1"],
  },
  {
    name: "a scout: its concern and report",
    handle: "scout:sc1",
    arrange: () => {
      core.scout = { id: "sc1", concern: "Where do sessions live?", questions: [], state: "done", error: null, report: "In genai-host.", caller: { kind: "session", id: "p1" }, plan: null }
      core.waveList = waveList({})
    },
    overview: /## Report\s+In genai-host\./,
    sessionIds: [],
  },
]

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  core.tasks = []
  core.waveList = null
  core.waveDetail = null
  core.scout = null
  api.fetchLegacySessionItems.mockClear()
  api.callFactory.mockClear()
})

function SteppingPage() {
  const [handle, setHandle] = useState("coder:t1")
  return <AgentPage handle={handle} onOpenAgent={setHandle} />
}

describe("AgentPage", () => {
  it.each(CASES)("$name", async ({ handle, arrange, overview, sessionIds }) => {
    arrange()
    render(<AgentPage handle={handle} onOpenAgent={() => {}} />)

    expect(await screen.findByText(overview)).toBeTruthy()
    const lastSessionId = sessionIds.at(-1)
    if (lastSessionId === undefined) {
      expect(screen.queryByRole("button", { name: /Open session/ })).toBeNull()
      return
    }
    // A task shows its own session until its wave's rows answer
    await waitFor(() => expect(screen.getAllByRole("button", { name: /Open session/ })).toHaveLength(sessionIds.length))
    const sessionButtons = screen.getAllByRole("button", { name: /Open session/ })
    fireEvent.click(sessionButtons.at(-1)!)
    expect(await screen.findByRole("button", { name: "Overview" })).toBeTruthy()
    expect(api.fetchLegacySessionItems).toHaveBeenCalledWith(lastSessionId)
  })

  it("reads an open session of an orchestrator no more once the fallback found it stopped", async () => {
    vi.useFakeTimers()
    const listWith = (active: boolean) => waveList({
      orchestrators: [ORCHESTRATOR],
      agents: { ...WAVES_SAMPLE.agents, rows: [agentRow("orchestrator:w1", { sessionIds: ["o-1"], active })] },
    })
    core.waveList = listWith(true)
    render(<AgentPage handle="orchestrator:w1" onOpenAgent={() => {}} />)
    await act(() => vi.advanceTimersByTimeAsync(0))
    fireEvent.click(screen.getByRole("button", { name: "Open session" }))

    core.waveList = listWith(false)
    await act(() => vi.advanceTimersByTimeAsync(2 * RUNNING_FALLBACK_MS))
    api.callFactory.mockClear()
    api.fetchLegacySessionItems.mockClear()
    await act(() => vi.advanceTimersByTimeAsync(10 * RUNNING_FALLBACK_MS))
    expect(api.callFactory).not.toHaveBeenCalled()
    expect(api.fetchLegacySessionItems).not.toHaveBeenCalled()
  })

  it("follows its wave while the orchestrator idles, and reads again after a failed read", async () => {
    vi.useFakeTimers()
    const listOf = (doc: string) => waveList({
      orchestrators: [{ ...ORCHESTRATOR, wave: "wave0001-long", contracts: [{ name: doc, op: { op: "write_doc" } }] }],
      agents: { ...WAVES_SAMPLE.agents, rows: [agentRow("orchestrator:wave0001-long", { active: false })] },
    })
    core.waveList = waveList({})
    render(<AgentPage handle="orchestrator:wave0001-long" onOpenAgent={() => {}} />)
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(screen.getByText(/lists no orchestrator/)).toBeTruthy()

    core.waveList = listOf("first-contract")
    await act(() => vi.advanceTimersByTimeAsync(2 * RUNNING_FALLBACK_MS))
    expect(screen.getByText(/first-contract/)).toBeTruthy()

    core.waveList = listOf("second-contract")
    const followers = [...changes.listeners].filter(([, topics]) => topics?.includes("wave:wave0001"))
    expect(followers).toHaveLength(1)
    act(() => followers.forEach(([notify]) => void notify()))
    await act(() => vi.advanceTimersByTimeAsync(10_000))
    expect(screen.getByText(/second-contract/)).toBeTruthy()
  })

  it("says why a task cannot be loaded instead of loading forever", async () => {
    render(<AgentPage handle="coder:gone0001" onOpenAgent={() => {}} />)

    expect(await screen.findByText("factory: not found: task gone0001")).toBeTruthy()
    expect(screen.queryByText("Loading…")).toBeNull()
  })

  describe("keys j k h l", () => {
    const arrangeTwoTasks = async () => {
      core.tasks = [factoryTask("t1", { repo: "/git/a", wave: "w1", title: "First" }), factoryTask("t2", { repo: "/git/a", wave: "w1", title: "Second" })]
      core.waveList = waveList({
        waves: [factoryWave("w1", { repo: "/git/a", tasks: [waveTask("a", { taskId: "t1" }), waveTask("b", { taskId: "t2" })] })],
      })
      render(<SteppingPage />)
      await screen.findByText("task 1/2")
    }

    it("are typed into a focused textarea without scrolling or switching tasks", async () => {
      const scrollBy = vi.fn()
      Element.prototype.scrollBy = scrollBy
      await arrangeTwoTasks()
      const textarea = document.createElement("textarea")
      document.body.append(textarea)
      textarea.focus()

      const events = [..."hjkl"].map((key) => fireEvent.keyDown(textarea, { key }))

      expect(events).toEqual([true, true, true, true]) // none default-prevented, so the letter is inserted
      expect(scrollBy).not.toHaveBeenCalled()
      expect(screen.getByText("task 1/2")).toBeTruthy()
      textarea.remove()
    })

    it("still navigate with focus in the page", async () => {
      const scrollBy = vi.fn()
      Element.prototype.scrollBy = scrollBy
      await arrangeTwoTasks()

      fireEvent.keyDown(document.activeElement!, { key: "j" })
      fireEvent.keyDown(document.activeElement!, { key: "l" })

      expect(scrollBy).toHaveBeenCalledTimes(1)
      expect(await screen.findByText("task 2/2")).toBeTruthy()
      expect(await screen.findByText(/Second$/)).toBeTruthy()
      const taskReads = api.callFactory.mock.calls.filter(([action]) => action === "tasks.get").map(([, { id }]) => id)
      expect(taskReads).toEqual(["t1", "t2"])
    })
  })
})

describe("an agent beside a tab", () => {
  it("reads nothing while another tab is in front, and again once its tab returns", async () => {
    core.tasks = [factoryTask("t1", { repo: "/git/a", wave: null, running: true })]
    core.waveList = waveList({})
    act(() => frontTab.set("tab-a"))
    const id = showBeside(agentView.kind, { path: "coder:t1", projectSlug: null }, "tab-a")
    render(<><SnapContentLayer /><SnapSlot id={id} /></>)
    await waitFor(() => expect(api.callFactory.mock.calls.map(([action]) => action)).toContain("tasks.timeline"))
    vi.useFakeTimers()
    try {
      act(() => frontTab.set("tab-b"))
      // A read already begun may still end
      await act(() => vi.advanceTimersByTimeAsync(0))
      api.callFactory.mockClear()
      await act(() => vi.advanceTimersByTimeAsync(5 * RUNNING_FALLBACK_MS))
      expect(api.callFactory).not.toHaveBeenCalled()
      act(() => frontTab.set("tab-a"))
      await act(() => vi.advanceTimersByTimeAsync(RUNNING_FALLBACK_MS))
      expect(api.callFactory).toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
      act(() => { closeView(id); frontTab.set(null) })
    }
  })

  it("goes with h and l, so the overview's agent opens again after a step", async () => {
    core.tasks = [factoryTask("t1", { repo: "/git/a", wave: "w1", title: "First" }), factoryTask("t2", { repo: "/git/a", wave: "w1", title: "Second" })]
    core.waveList = waveList({
      waves: [factoryWave("w1", { repo: "/git/a", tasks: [waveTask("a", { taskId: "t1" }), waveTask("b", { taskId: "t2" })] })],
    })
    act(() => { frontTab.set("tab-a"); openAgent("coder:t1") })
    const [{ id }] = openViews.get()
    render(<><SnapContentLayer /><SnapSlot id={id} /></>)
    try {
      fireEvent.keyDown(await screen.findByText("task 1/2"), { key: "l" })
      expect(await screen.findByText("task 2/2")).toBeTruthy()
      expect(openViews.get()).toMatchObject([{ id, path: "coder:t2" }])
      act(() => openAgent("coder:t1"))
      expect(await screen.findByText("task 1/2")).toBeTruthy()
    } finally {
      act(() => { closeView(id); frontTab.set(null) })
    }
  })
})

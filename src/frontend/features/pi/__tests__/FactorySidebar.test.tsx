import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { Brainstorm, BrainstormRef } from "@/lib/domain/brainstorm"
import type { FactoryPlan } from "@/lib/domain/factory"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "@/features/editor/FilePanel"
import { BtwTab } from "../BtwPanel"
import type { BtwThread } from "../btw"
import { FactoryBrainstorm, FactorySidebar } from "../FactorySidebar"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01", by: "me" })
const spec = (id: string, seq: number, title: string, ideas: string[] = []) =>
  ({ ...meta(id, seq), plan_name: "p1", title, ideas, today: [], requirements: ["r"], constraints: [], priority: 0 })
const BRAINSTORM: Brainstorm = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 2, items: [{ ...meta("i2", 2), title: "Idea B", text: "", priority: 1 }, { ...meta("i1", 1), title: "Idea A", text: "", priority: 0 }] },
    question: {
      seq: 4,
      items: [
        { ...meta("q1", 3), title: "Open question", text: "", idea: ["i1"], state: "open" },
        { ...meta("q2", 4), title: "Answered question", text: "", idea: [], state: "answered" },
      ],
    },
    decision: { seq: 5, items: [{ ...meta("d1", 5), title: "Decision", text: "", closes_questions: ["q2"], ideas: ["i1"], priority: 0 }] },
    plan: {
      seq: 7,
      items: [
        { ...meta("p1", 6), plan_name: "p1", approved: "yes", priority: 1 },
        { ...meta("p2", 7), plan_name: "p2", approved: "no", priority: 0 },
      ],
    },
    specification: { seq: 9, items: [spec("s1", 8, "Spec one", ["i1"]), spec("s2", 9, "Spec two")] },
  },
  tree: { plans: [], ideas: [], questions: [], decisions: [] },
}
const PLAN_1 = {
  store: "repo/p1", at: "2025-01-02", goals: [], execution: null,
  waves: [{ id: "w1", tag: "p1/w1", title: "w", stage: "building", goals: [], cost: 1, tasks: [] }],
} as FactoryPlan

const store: Record<string, string> = {}

beforeEach(() => {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => { store[key] = value },
    removeItem: (key: string) => { delete store[key] },
  })
  api.callFactory.mockImplementation(async (action: string, params: { plan?: string }) => {
    if (action === "brainstorm.get") return BRAINSTORM
    if (action === "plans.get" && params.plan === "repo/p1") return PLAN_1
    throw new api.ApiError("no plan", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const key of Object.keys(store)) delete store[key]
})

const groupButton = (label: string) => screen.getByRole("button", { name: new RegExp(`^${label} \\d`) })
const hasNewDot = (label: string) => within(groupButton(label)).queryByRole("img", { name: "new" }) !== null

describe("FactorySidebar", () => {
  it("shows the groups with counts and new dots, and marks an opened group seen", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await waitFor(() => expect(groupButton("In factory")).toHaveTextContent("In factory1"))

    const groups = [["Ideas", 2], ["To discuss", 1], ["Decisions", 1], ["Plans", 2], ["In factory", 1]] as const
    const names = screen.getAllByRole("button").filter((button) => button.hasAttribute("aria-expanded")).map((button) => button.textContent)
    expect(names).toEqual(groups.map(([label, count]) => `${label}${count}`))
    for (const [label] of groups) expect(hasNewDot(label)).toBe(true)

    fireEvent.click(groupButton("Ideas"))
    await waitFor(() => expect(hasNewDot("Ideas")).toBe(false))
    expect(JSON.parse(store[`gigachad:brainstorm-seen:${REF.store}`]!).logs.idea).toBe(2)
    expect(hasNewDot("To discuss")).toBe(true)

    fireEvent.click(groupButton("Plans"))
    fireEvent.click(screen.getByRole("button", { name: "p1" }))
    expect(screen.getByRole("button", { name: "Spec one" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Spec two" })).toBeInTheDocument()

    fireEvent.click(groupButton("In factory"))
    expect(screen.getAllByText("p1").length).toBeGreaterThan(1)
  })

  it("lists every question with its state and resolves the refs of decisions and specifications", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} />)
    await waitFor(() => expect(groupButton("To discuss")).toHaveTextContent("To discuss1"))

    fireEvent.click(groupButton("To discuss"))
    const openRow = screen.getByRole("button", { name: /^Open question/ })
    const answeredRow = screen.getByRole("button", { name: /^Answered question/ })
    expect(within(openRow).getByRole("img", { name: "open" })).toBeInTheDocument()
    expect(within(answeredRow).getByRole("img", { name: "answered" })).toBeInTheDocument()

    fireEvent.click(groupButton("Decisions"))
    fireEvent.click(screen.getByRole("button", { name: "Decision" }))
    expect(within(screen.getByRole("list", { name: "Answers" })).getByText("Answered question")).toBeInTheDocument()
    expect(within(screen.getByRole("list", { name: "Ideas" })).getByText("Idea A")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Decision" }))

    fireEvent.click(groupButton("Plans"))
    fireEvent.click(screen.getByRole("button", { name: "p1" }))
    fireEvent.click(screen.getByRole("button", { name: "Spec one" }))
    expect(within(screen.getByRole("list", { name: "Ideas" })).getByText("Idea A")).toBeInTheDocument()
  })
})

function WorkingDirectory({ directory }: { directory: string }) {
  useTabWorkingDirectory(directory)
  return null
}

function OpenFileButton({ path }: { path: string }) {
  const openFile = useOpenFile()
  return <button onClick={() => openFile(path)}>open file</button>
}

describe("FactorySidebar in the file panel", () => {
  it("shares one panel with btw and an open file: tabs in order, the file named relative to the working directory", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    const tab = { tab: { id: "tab-1" } } as TabContextValue
    const btwThread: BtwThread = { id: "btw-1", question: "why?", answer: "", status: "streaming", followUps: [], createdAt: "2026-01-01T00:00:00Z" }
    const btwActions = { followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn() }
    render(
      <TabContext.Provider value={tab}>
        <FilePanelProvider>
          <WorkingDirectory directory="/git/repo" />
          <FactorySidebar brainstormRef={REF} />
          <BtwTab threads={[btwThread]} actions={btwActions} />
          <OpenFileButton path="/git/repo/docs/plot.png" />
          <FilePanelSlot />
        </FilePanelProvider>
      </TabContext.Provider>,
    )
    const tabNames = () => screen.getAllByRole("tab").map((tabButton) => tabButton.textContent)
    expect(tabNames()).toEqual(["Brainstorm", "btw"])
    expect(screen.getByRole("tab", { name: "btw" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("button", { name: "open file" }))
    expect(await screen.findByRole("tab", { name: "docs/plot.png" })).toBeInTheDocument()
    expect(screen.getAllByRole("complementary", { name: "File panel" })).toHaveLength(1)
    expect(tabNames()).toEqual(["Brainstorm", "btw", "docs/plot.png"])
    expect(screen.getByRole("tab", { name: "docs/plot.png" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("tab", { name: "Brainstorm" }))
    expect(screen.getByRole("tab", { name: "Brainstorm" })).toHaveAttribute("aria-selected", "true")
    await waitFor(() => expect(groupButton("Ideas")).toBeInTheDocument())

    fireEvent.click(screen.getByRole("button", { name: "Close btw" }))
    expect(btwActions.dismiss).toHaveBeenCalledWith("btw-1")
  })
})

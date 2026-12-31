// Tests of the factory overview's cards, the documents opened from them, and when the overview reads.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { ApiError } from "@/lib/client"
import type { Brainstorm } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), listDecided: vi.fn(async () => []), updateUserSettings: vi.fn(async () => ({})) }))

const notices = vi.hoisted(() => ({ listeners: new Set<() => unknown>() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => unknown) => {
    notices.listeners.add(listener)
    return () => notices.listeners.delete(listener)
  },
}))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { CAPTURED_RELEASE_STATUS } from "@/lib/domain/__tests__/releaseStatusCaptured"
import { taskRow } from "@/lib/domain/__tests__/taskRowSample"
import { AgentWindowContext } from "../agentWindow"
import { FactorySidebar } from "../FactorySidebar"
import { brainstormOf, decision, graphNode, idea, plan, question, REF, specification } from "./brainstormBuilders"
import { BrainstormWithPage } from "./brainstormWithPage"

/**
 * - Map idea: an open question (Needs you), one of two ideas the landed plan lean-3 comes from
 * - Root idea: landed; its question answered by a decision, and an owner decision, both in lean-3's chain
 * - overview: not approved (Needs you); building-plan: started, one reviewing wave and a dangling link
 */
const BRAINSTORM = brainstormOf(
  {
    idea: [idea("iA", { title: "Map idea" }), idea("iB", { title: "Root idea" }), idea("iP", { title: "Parked idea", parked: "yes" })],
    question: [
      question("qA", ["iA"], { title: "Where does it go?", text: "Filed at the lowest common directory" }),
      question("qB", ["iB"], { title: "Which store?", text: "" }),
    ],
    decision: [decision("dB", ["qB"], { title: "One store" }), decision("dD", ["iB"], { title: "Use typed fields" })],
    plan: [
      plan("pL", { plan_name: "lean-3", factory_plans: ["repo/lean-3"] }),
      plan("pN", { plan_name: "overview", approved: "no" }),
      plan("pB", { plan_name: "building-plan", factory_plans: ["repo/building-plan"] }),
    ],
    specification: [
      specification("sL1", "lean-3", { title: "Typed store", from: ["dB", "dD"] }),
      specification("sL2", "lean-3", { title: "Map pages", from: ["iA"] }),
      specification("sN", "overview", {
        title: "feat(pi): flat overview", repo: "/git/gigachad-bot", today: [], requirements: ["Must"], constraints: [],
      }),
      specification("sB", "building-plan", { title: "Build it", from: ["missing-id"] }),
    ],
  },
  [
    graphNode("wave", "wB", ["sB"], { title: "m1/w1: Build", status: "building", state: "reviewing" }),
    graphNode("agent", "architect:repo/building-plan", ["pB"], {
      title: "Planner", status: "building",
      agent: { role: "architect", tier: "huge", model: null, thinking: null, cacheShare: null, handle: "architect:repo/building-plan", sessionIds: [] },
    }),
    graphNode("future", "x1", [], { title: "From a newer factory" }),
  ],
  {
    iB: "landed", iP: "parked", qB: "answered", dB: "landed", dD: "landed", pL: "landed", pN: "planned", pB: "building",
    sL1: "landed", sL2: "landed", sN: "planned", sB: "building",
  },
)

const scrolledCards: Element[] = []

beforeAll(() => {
  Element.prototype.scrollIntoView = function (this: Element) { scrolledCards.push(this) }
})

beforeEach(() => {
  scrolledCards.length = 0
  // A thread socket that never opens: each opening would read the decisions again, at its own moment
  stubFakeSocket()
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => vi.unstubAllGlobals())

const renderBrainstorm = async (brainstormRef = REF) => {
  render(<BrainstormWithPage brainstormRef={brainstormRef} origin="session-1" />)
  await screen.findByRole("group", { name: "Map idea" })
}
const section = (title: string) => screen.getByRole("region", { name: title })
const sectionToggle = (title: string) => within(section(title)).getAllByRole("button")[0]
const card = (title: string) => screen.getByRole("group", { name: title })
const documentPage = (title: string) => screen.getByRole("article", { name: title })

describe("FactoryBrainstorm overview", () => {
  it("draws the groups with their counts and Planning's non-empty sections, Landed and Parked closed", async () => {
    await renderBrainstorm()

    const sectionTitles = screen.getAllByRole("region").map((region) => region.getAttribute("aria-label"))
    expect(sectionTitles).toEqual(["Decide", "Planning", "Needs you", "Parked", "Building", "Landed"])
    expect(sectionToggle("Planning")).toHaveTextContent("Planning3")
    expect(sectionToggle("Needs you")).toHaveTextContent("Needs you2")
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "false")
    expect(sectionToggle("Landed")).toHaveTextContent("Landed2")
    expect(sectionToggle("Parked")).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("group", { name: "lean-3" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Only open" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Docs" })).toBeNull()
  })

  it("links what waits on the owner from the cards to its Decide row, with the accent only there", async () => {
    await renderBrainstorm()

    const mapIdea = card("Map idea")
    expect(within(mapIdea).queryByText("Filed at the lowest common directory")).toBeNull()
    expect(within(mapIdea).getAllByRole("img", { name: "needs you" })).toHaveLength(2)
    fireEvent.click(within(mapIdea).getByRole("button", { name: "1 open question · Decide" }))
    expect(within(section("Decide")).getByText("Filed at the lowest common directory")).toBeInTheDocument()
    expect(scrolledCards.map((element) => element.getAttribute("data-decision-id"))).toEqual(["question:qA"])
    const overview = card("overview")
    expect(within(overview).getByText("flat overview")).toBeInTheDocument()
    expect(within(overview).getByText("1 specification")).toBeInTheDocument()
    expect(within(card("building-plan")).queryByRole("img", { name: "needs you" })).toBeNull()
  })

  it("draws a plan reached from two ideas once, with its cost only in the tree's cost column and no token counts", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))

    expect(screen.getAllByRole("group", { name: "lean-3" })).toHaveLength(1)
    expect(within(card("lean-3")).getByText("2/2 landed")).toBeInTheDocument()
    expect(within(card("lean-3")).queryByLabelText("Cost")).toBeNull()
    expect(card("Root idea").querySelector("[data-column='cost']")).toBeNull()
    expect(screen.queryByText(/↑/)).toBeNull()
  })

  it("opens a card's document with real headings and an outline, while the list keeps decisions and requirements out", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("Must")).toBeNull()
    fireEvent.click(sectionToggle("Landed"))
    expect(within(card("Root idea")).queryByText("Use typed fields")).toBeNull()

    fireEvent.click(within(card("Map idea")).getByRole("button", { name: "lean-3" }))
    const page = documentPage("lean-3")
    expect(screen.getByRole("region", { name: "Needs you" })).toBeInTheDocument()
    expect(within(page).getByRole("heading", { level: 2, name: "lean-3" })).toBeInTheDocument()
    const headings = within(page).getAllByRole("heading", { level: 3 }).map((heading) => heading.textContent)
    expect(headings).toEqual(["Comes from", "Questions", "Decisions"])
    const outline = within(page).getByRole("navigation", { name: "Outline" })
    expect(within(outline).getAllByRole("button").map((entry) => entry.textContent)).toEqual(headings)
    expect(within(page).getAllByRole("button", { name: "Root idea" })).toHaveLength(1)
    expect(within(page).getAllByText("Which store?")).toHaveLength(1)
    expect(within(page).getAllByText("→ One store")).toHaveLength(1)
    expect(within(page).getAllByText("Use typed fields")).toHaveLength(1)

    fireEvent.click(within(outline).getByRole("button", { name: "Decisions" }))
    expect(scrolledCards).toEqual([within(page).getByRole("heading", { name: "Decisions" })])

    fireEvent.click(within(page).getByRole("button", { name: "Root idea" }))
    expect(within(documentPage("Root idea")).getByRole("heading", { level: 2, name: "Root idea" })).toBeInTheDocument()
  })

  it("opens a specification line as its plan's document with that specification unfolded", async () => {
    await renderBrainstorm()
    fireEvent.click(within(card("overview")).getByRole("link", { name: "flat overview" }))

    const page = documentPage("overview")
    const specifications = within(page).getByRole("region", { name: "Specifications" })
    expect(within(specifications).getByRole("button", { name: /flat overview/, expanded: true })).toBeInTheDocument()
    expect(within(specifications).getByText("Must")).toBeInTheDocument()
  })

  it("shows the whole tree of a landed plan once opened, and its new state after a changed answer", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))
    fireEvent.click(within(card("lean-3")).getByRole("button", { name: "Expand lean-3" }))
    const specificationTitles = () => within(card("lean-3")).getAllByRole("link").map((link) => link.textContent)
    expect(specificationTitles()).toEqual(["Typed store", "Map pages"])

    const { logs, graph } = BRAINSTORM
    const added = specification("sL3", "lean-3", { title: "Late addition" })
    const changed: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...logs, specification: { ...logs.specification, items: [...logs.specification.items, added] } },
      graph: { ...graph, nodes: [...graph.nodes, graphNode("specification", "sL3", [], { status: "landed" })] },
    }
    api.callFactory.mockImplementation(async () => changed)
    await act(async () => notices.listeners.forEach((listener) => { void listener() }))

    await waitFor(() => expect(specificationTitles()).toEqual(["Typed store", "Map pages", "Late addition"]))
    expect(within(card("lean-3")).getByText("3/3 landed")).toBeInTheDocument()
  })

  it("marks a done specification", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))
    fireEvent.click(within(card("lean-3")).getByRole("button", { name: "Expand lean-3" }))
    fireEvent.click(within(card("lean-3")).getByRole("link", { name: "Typed store" }))

    expect(within(documentPage("lean-3")).getByRole("button", { name: /^done\s*Typed store$/ })).toHaveAttribute("aria-expanded", "true")
  })

  it("marks the card whose document is open and keeps the list as it was", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))
    fireEvent.click(within(card("overview")).getByRole("button", { name: "overview" }))

    expect(documentPage("overview")).toBeInTheDocument()
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "true")
    expect(within(card("overview")).getByRole("button", { name: "overview" })).toHaveAttribute("aria-current", "true")
    expect(card("lean-3").querySelector("[aria-current=true]")).toBeNull()
  })

  it("keeps a specification unfolded across a re-read", async () => {
    await renderBrainstorm()
    fireEvent.click(within(card("overview")).getByRole("button", { name: "overview" }))
    const page = documentPage("overview")
    fireEvent.click(within(page).getByRole("button", { name: /flat overview/, expanded: false }))
    const requirements = within(page).getByText("Must")
    const readCount = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
    const readsBefore = readCount()
    fireEvent.click(within(card("overview")).getByRole("button", { name: "Approve" }))
    await waitFor(() => expect(readCount()).toBeGreaterThan(readsBefore))
    expect(within(page).getByText("Must")).toBe(requirements)
  })

  it("opens a specification's plan in its architect's window from its tree row", async () => {
    const openAgentWindow = vi.fn()
    render(<AgentWindowContext.Provider value={openAgentWindow}><BrainstormWithPage brainstormRef={REF} origin="session-1" /></AgentWindowContext.Provider>)
    fireEvent.click(within(await screen.findByRole("group", { name: "building-plan" })).getByRole("button", { name: /architect/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("architect:repo/building-plan")
  })

  it("renders an unknown node kind and a dangling link without error", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("From a newer factory")).toBeNull()
    expect(within(card("building-plan")).getByText("Build it")).toBeInTheDocument()
    fireEvent.click(within(card("building-plan")).getByRole("link", { name: "Build it" }))
    expect(within(documentPage("building-plan")).getByText("m1/w1: Build")).toBeInTheDocument()
  })

  it("renders items older than their record's fields: an idea without parked, a plan without factory_plans, a specification without constraints", async () => {
    const withoutField = <T extends object>(item: T, field: keyof T) =>
      Object.fromEntries(Object.entries(item).filter(([key]) => key !== field)) as T
    const { idea: ideaLog, plan: planLog, specification: specificationLog } = BRAINSTORM.logs
    const oldBrainstorm: Brainstorm = {
      ...BRAINSTORM,
      logs: {
        ...BRAINSTORM.logs,
        idea: { ...ideaLog, items: ideaLog.items.map((item) => (item.id === "iA" ? withoutField(item, "parked") : item)) },
        plan: { ...planLog, items: planLog.items.map((item) => (item.id === "pN" ? withoutField(item, "factory_plans") : item)) },
        specification: {
          ...specificationLog,
          items: specificationLog.items.map((item) => (item.id === "sN" ? withoutField(item, "constraints") : item)),
        },
      },
    }
    api.callFactory.mockImplementation(async () => oldBrainstorm)
    await renderBrainstorm()

    expect(within(section("Needs you")).getByRole("group", { name: "Map idea" })).toBeInTheDocument()
    const overview = card("overview")
    expect(within(overview).getByRole("button", { name: "Approve" })).toBeInTheDocument()
    fireEvent.click(within(overview).getByRole("link", { name: "flat overview" }))
    expect(within(documentPage("overview")).getByRole("button", { name: "Edit Limits" })).toBeInTheDocument()
  })

  it("says it is loading, then why the brainstorm could not be read, instead of showing an empty tab", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    const read = Promise.withResolvers<never>()
    api.callFactory.mockImplementation((action: string) => action === "tasks.list"
      ? Promise.resolve({ tasks: [] })
      : read.promise)
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    expect(screen.getByText("Loading the brainstorm…")).toBeInTheDocument()

    await act(async () => read.reject(new ApiError("undefined is not an object", 500, "failed")))
    expect(screen.getByRole("alert")).toHaveTextContent("The brainstorm could not be read: undefined is not an object")
    expect(screen.queryByText("Loading the brainstorm…")).not.toBeInTheDocument()
  })
})

describe("FactorySidebar reads", () => {
  const RUNNING_TASK = taskRow()
  const READS = ["brainstorm.get", "tasks.list", "release.status"]

  it("rest while the overview is out of sight; shown again, the last cards stay until the current ones arrive", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return BRAINSTORM
      if (action === "tasks.list") return { tasks: [RUNNING_TASK] }
      if (action === "release.status") return CAPTURED_RELEASE_STATUS
      throw new ApiError("unknown", 404, "not_found")
    })
    const overview = (isShown: boolean) => <FactorySidebar brainstormRef={REF} isFactorySession={false} origin="session-1" isShown={isShown} onOpenItem={vi.fn()} selectedId={null} revealDecisionId={null} onRevealed={vi.fn()} />
    const { rerender } = render(overview(true))
    const readCounts = () => [
      ...READS.map((read) => api.callFactory.mock.calls.filter(([action]) => action === read).length),
      api.listDecided.mock.calls.length,
    ]
    await screen.findByRole("group", { name: "Map idea" })
    await screen.findByRole("group", { name: RUNNING_TASK.title })

    rerender(overview(false))
    const readsBefore = readCounts()
    await act(async () => notices.listeners.forEach((listener) => { void listener() }))
    expect(readCounts()).toEqual(readsBefore)

    rerender(overview(true))
    expect(screen.getByRole("group", { name: "Map idea" })).toBeInTheDocument()
    expect(screen.getByRole("group", { name: RUNNING_TASK.title })).toBeInTheDocument()
    await waitFor(() => expect(readCounts()).toEqual(readsBefore.map((count) => count + 1)))
  })
})

// Tests of the factory's tree, the pages opened from it, and when the tree reads.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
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
import { FactorySidebar } from "../FactorySidebar"
import { brainstormOf, decision, graphNode, idea, plan, question, REF, specification } from "./brainstormBuilders"
import { BrainstormWithPage } from "./brainstormWithPage"

/**
 * - Map idea: an open question, one of two ideas the landed plan lean-3 comes from
 * - Root idea: landed; its question answered by a decision, and an owner decision, both in lean-3's chain
 * - overview: waits for approval; building-plan: started, one reviewing wave and a dangling link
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

beforeEach(() => {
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
  await screen.findByRole("group", { name: "building-plan" })
}
const section = (title: string) => screen.getByRole("region", { name: title })
const sectionToggle = (title: string) => within(section(title)).getAllByRole("button")[0]
const card = (title: string) => screen.getByRole("group", { name: title })
const documentPage = (title: string) => screen.getByRole("article", { name: title })
const openRow = (title: string) => fireEvent.click(within(card(title)).getByRole("button", { name: title }))

describe("the factory's tree", () => {
  it("groups what waits, runs, comes next and landed, leaves out empty groups and starts the quiet ones closed", async () => {
    await renderBrainstorm()

    const groups = screen.getAllByRole("region").map((region) => [region.getAttribute("aria-label"), within(region).getAllByRole("button")[0].getAttribute("aria-expanded")])
    expect(groups).toEqual([["Waits for you", "true"], ["Being built", "true"], ["Landed earlier", "false"], ["Ideas", "false"], ["Parked", "false"]])
    expect(sectionToggle("Waits for you")).toHaveTextContent("Waits for you2")
    expect(sectionToggle("Landed earlier")).toHaveTextContent("Landed earlier2")
    expect(screen.queryByRole("group", { name: "lean-3" })).toBeNull()
  })

  it("lists a plan that waits for approval only under what waits, which approves it", async () => {
    await renderBrainstorm()

    expect(screen.queryByRole("group", { name: "overview" })).toBeNull()
    fireEvent.click(within(section("Waits for you")).getByRole("button", { name: /overview/ }))
    fireEvent.click(within(section("Waits for you")).getByRole("button", { name: "Approve" }))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("brainstorm.call",
      expect.objectContaining({ record: "plan", op: "edit", id: "pN", data: { approved: "yes" } }), expect.anything()))
  })

  it("shows the goals of a plan being built, and those of a landed one once unfolded", async () => {
    await renderBrainstorm()
    expect(within(card("building-plan")).getByRole("button", { name: "Build it" })).toBeInTheDocument()

    fireEvent.click(sectionToggle("Landed earlier"))
    expect(within(card("lean-3")).queryByRole("button", { name: "Map pages" })).toBeNull()
    fireEvent.click(within(card("lean-3")).getByRole("button", { name: "Goals of lean-3" }))
    expect(within(card("lean-3")).getByRole("button", { name: "Map pages" })).toBeInTheDocument()
  })

  it("opens a plan's page: its goals, the questions and decisions behind it, and links to where it comes from", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed earlier"))
    openRow("lean-3")

    const page = documentPage("lean-3")
    expect(within(page).getByRole("heading", { level: 2, name: "lean-3" })).toBeInTheDocument()
    expect(await within(page).findByRole("button", { name: "Typed store" })).toBeInTheDocument()
    fireEvent.click(within(page).getByRole("button", { name: "More" }))
    expect(within(page).getAllByText("Which store?")).toHaveLength(1)
    expect(within(page).getAllByText("→ One store")).toHaveLength(1)
    expect(within(page).getAllByText("Use typed fields")).toHaveLength(1)

    fireEvent.click(within(page).getByRole("button", { name: "Root idea" }))
    expect(within(documentPage("Root idea")).getByRole("heading", { level: 2, name: "Root idea" })).toBeInTheDocument()
  })

  it("shows what a landed plan changed by its changelog entries", async () => {
    api.callFactory.mockImplementation(async (action: string) => action === "repos.changelog"
      ? { markdown: "# 2026-12-31\n\n## feat(ui): Typed records\n\n*Brainstorm plan lean-3 · `abc`*\n\n- Records load faster" }
      : BRAINSTORM)
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed earlier"))
    openRow("lean-3")

    const changes = await screen.findByRole("region", { name: "What changed" })
    expect(changes).toHaveTextContent("Records load faster")
  })

  it("says that the changelog could not be read beside the plan's goals", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "repos.changelog") throw new Error("factory is down")
      return BRAINSTORM
    })
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed earlier"))
    openRow("lean-3")

    expect(await screen.findByText(/What changed could not be read: factory is down/)).toBeInTheDocument()
    expect(within(documentPage("lean-3")).getByRole("button", { name: "Typed store" })).toBeInTheDocument()
  })

  it("opens a goal's page with what must hold, and marks the goal in the tree", async () => {
    await renderBrainstorm()
    fireEvent.click(within(card("building-plan")).getByRole("button", { name: "Build it" }))

    expect(within(documentPage("Build it")).getByRole("region", { name: "What must hold" })).toBeInTheDocument()
    expect(within(card("building-plan")).getByRole("button", { name: "Build it" })).toHaveAttribute("aria-current", "true")
  })

  it("renders an unknown node kind and a dangling link without error", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("From a newer factory")).toBeNull()
    openRow("building-plan")
    expect(documentPage("building-plan")).toBeInTheDocument()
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

    fireEvent.click(sectionToggle("Ideas"))
    expect(card("Map idea")).toBeInTheDocument()
    fireEvent.click(within(section("Waits for you")).getByRole("button", { name: /overview/ }))
    fireEvent.click(within(section("Waits for you")).getByRole("button", { name: "Open plan" }))
    fireEvent.click(within(documentPage("overview")).getByRole("button", { name: /flat overview/, expanded: false }))
    expect(within(documentPage("overview")).getByRole("button", { name: "Edit Limits" })).toBeInTheDocument()
  })

  it("says it is loading, then why the brainstorm could not be read, instead of showing an empty tab", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    const read = Promise.withResolvers<never>()
    api.callFactory.mockImplementation((action: string) => action === "tasks.list"
      ? Promise.resolve({ tasks: [] })
      : read.promise)
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    expect(screen.getByText("Loading the plans…")).toBeInTheDocument()

    await act(async () => read.reject(new ApiError("undefined is not an object", 500, "failed")))
    expect(screen.getByRole("alert")).toHaveTextContent("The brainstorm could not be read: undefined is not an object")
    expect(screen.queryByText("Loading the plans…")).not.toBeInTheDocument()
  })
})

describe("FactorySidebar reads", () => {
  const RUNNING_TASK = taskRow({ title: "The running task" })
  const READS = ["brainstorm.get", "tasks.list", "release.status"]

  it("rest while the overview is out of sight; shown again, the last cards stay until the current ones arrive", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return BRAINSTORM
      if (action === "tasks.list") return { tasks: [RUNNING_TASK] }
      if (action === "release.status") return CAPTURED_RELEASE_STATUS
      throw new ApiError("unknown", 404, "not_found")
    })
    const overview = (isShown: boolean) => <FactorySidebar brainstormRef={REF} viewOf="session" ownIds={null} origin="session-1" isShown={isShown} onOpenItem={vi.fn()} onOpenAnalytics={vi.fn()} selectedId={null} />
    const { rerender } = render(overview(true))
    const readCounts = () => [
      ...READS.map((read) => api.callFactory.mock.calls.filter(([action]) => action === read).length),
      api.listDecided.mock.calls.length,
    ]
    await screen.findByRole("group", { name: "building-plan" })
    await screen.findByRole("group", { name: RUNNING_TASK.title })

    rerender(overview(false))
    const readsBefore = readCounts()
    await act(async () => notices.listeners.forEach((listener) => { void listener() }))
    expect(readCounts()).toEqual(readsBefore)

    rerender(overview(true))
    expect(screen.getByRole("group", { name: "building-plan" })).toBeInTheDocument()
    expect(screen.getByRole("group", { name: RUNNING_TASK.title })).toBeInTheDocument()
    await waitFor(() => expect(readCounts()).toEqual(readsBefore.map((count) => count + 1)))
  })
})

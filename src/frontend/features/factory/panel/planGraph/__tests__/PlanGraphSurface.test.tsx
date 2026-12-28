// The surface's own state (what is open, the ended switch) against new `work` objects, as every re-read of the factory brings one.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { DiagramDetail } from "@/components/diagram/useDiagramDetail"
import { nodeFacts } from "@/features/factory/panel/planGraph/planGraphModel"
import { PlanGraphSurface } from "@/features/factory/panel/planGraph/PlanGraphSurface"
import type { WorkGraph, WorkNode } from "agent-factory/answers"

const renderedCardIds = vi.hoisted((): string[] => [])
// The real frame, which every card is drawn in: tells which cards rendered
vi.mock("@/components/diagram/DiagramCard", async (importOriginal) => {
  const { DiagramCard } = await importOriginal<typeof import("@/components/diagram/DiagramCard")>()
  return {
    DiagramCard: (props: Parameters<typeof DiagramCard>[0] & { "data-plan-graph-card"?: string }) => {
      renderedCardIds.push(props["data-plan-graph-card"]!)
      return DiagramCard(props)
    },
  }
})

const zoom = vi.hoisted((): { detail: DiagramDetail } => ({ detail: "full" }))
vi.mock("@/components/diagram/useDiagramDetail", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/components/diagram/useDiagramDetail")>(),
  useDiagramDetail: () => zoom.detail,
}))

// No WebAssembly here: connections stay unrouted, as before libavoid loads.
vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/domain/edgeRouting")>(),
  loadRouter: () => Promise.resolve(false),
}))

const node = (kind: WorkNode["kind"], id: string, state: WorkNode["state"], extra: Partial<WorkNode> = {}): WorkNode =>
  ({ kind, id, title: `Title of ${id}`, state, why: null, progress: null, parent: null, after: [], actions: [], ...extra })

const WORK: WorkGraph = {
  nodes: [
    node("plan", "ended", "done"),
    node("plan", "current", "running"),
    node("wave", "first", "running", { parent: "current" }),
    node("wave", "second", "waiting", { parent: "current", after: [{ id: "first", reason: null, fulfilled: false }] }),
    node("task", "task", "running", { parent: "first" }),
  ],
}
const PLAN_IDS = new Set(["ended", "current"])
const ignoreSelection = () => {}

const surface = (work: WorkGraph, selectedId: string | null = null) =>
  <PlanGraphSurface work={work} shownPlanIds={PLAN_IDS} factsById={new Map()} nowMs={0} selectedId={selectedId} onSelect={ignoreSelection} />
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const hasCard = (id: string) => screen.queryByText(`Title of ${id}`) !== null

// jsdom lays nothing out and observes no sizes, and the surface waits for a box with a size
beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(800)
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(600)
})
afterEach(() => {
  zoom.detail = "full"
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it("keeps opened cards and the ended switch when new work brings changed states", () => {
  const { rerender } = render(surface(WORK))
  press("Show 1 ended plan")
  press("Open Title of current")
  press("Open Title of first")

  const changedNodes = WORK.nodes.map((current) => current.id === "first" || current.id === "task" ? { ...current, state: "done" as const } : { ...current })
  rerender(surface({ nodes: changedNodes }))

  expect(["ended", "current", "first", "second", "task"].filter(hasCard)).toEqual(["ended", "current", "first", "second", "task"])
  expect(screen.getAllByText("Finished")).toHaveLength(3)
})

it("offers parked plans when nothing else is drawn, and shows one selected from outside", () => {
  const work = { nodes: [node("plan", "current", "parked")] }
  const { rerender } = render(surface(work))
  expect(hasCard("current")).toBe(false)
  press("Show 1 parked plan")
  expect(hasCard("current")).toBe(true)
  press("Hide 1 parked plan")

  rerender(surface(work, "current"))

  expect(hasCard("current")).toBe(true)
})

it("frames the next plan after hiding the ended plans emptied the surface", () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800)
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600)
  vi.useFakeTimers()
  const ended = node("plan", "ended", "done")
  const { container, rerender } = render(surface({ nodes: [ended] }))
  press("Show 1 ended plan")
  // React Flow hands out its camera in a timer
  act(() => { vi.runAllTimers() })
  press("Hide 1 ended plan")

  rerender(surface({ nodes: [ended, node("plan", "current", "draft")] }))

  expect(hasCard("current")).toBe(true)
  const viewport = container.querySelector<HTMLElement>(".react-flow__viewport")
  // One card of 256 px, centred in 800 px at full size
  expect(viewport?.style.transform).toBe("translate(272px,24px) scale(1)")
})

it("brings a card selected from the start into sight once the surface is ready", () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800)
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600)
  // No glide: the camera is there at once
  vi.stubGlobal("matchMedia", () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.useFakeTimers()
  const waveIds = ["wave-1", "wave-2", "wave-3", "wave-4", "wave-5"]
  const waves = waveIds.map((id, index) =>
    node("wave", id, "waiting", { parent: "current", after: index === 0 ? [] : [{ id: waveIds[index - 1], reason: null, fulfilled: false }] }))
  const cameraLeft = (selectedId: string) => {
    const { container, unmount } = render(<PlanGraphSurface work={{ nodes: [node("plan", "current", "running"), ...waves] }} shownPlanIds={PLAN_IDS} factsById={new Map()}
      nowMs={0} selectedId={selectedId} onSelect={ignoreSelection} focusPlanId="current" />)
    act(() => { vi.runAllTimers() })
    const { transform } = container.querySelector<HTMLElement>(".react-flow__viewport")!.style
    unmount()
    return Number(/translate\((-?[\d.]+)px/.exec(transform)![1])
  }

  expect(cameraLeft("wave-1")).toBeGreaterThan(0)
  // Five cards of 256 px in 800 px
  expect(cameraLeft("wave-5")).toBeLessThan(-200)
})

it("drops a card that vanished from work, also when it was open and selected", () => {
  const { rerender } = render(surface(WORK, "first"))
  press("Open Title of current")
  press("Open Title of first")

  const remainingNodes = WORK.nodes.filter(({ id }) => id !== "first" && id !== "task").map((current) => ({ ...current, after: [] }))
  rerender(surface({ nodes: remainingNodes }, "first"))

  expect(["current", "first", "second", "task"].filter(hasCard)).toEqual(["current", "second"])
})

it("shows a blocked task on its closed plan, and leads from the toolbar's count to that plan", () => {
  const nodes = WORK.nodes.map((current) => current.id === "task" ? { ...current, state: "stuck" as const } : current)
  const selectPlan = vi.fn()
  render(<PlanGraphSurface work={{ nodes }} shownPlanIds={PLAN_IDS} factsById={nodeFacts({ nodes }, [])} nowMs={0} selectedId={null} onSelect={selectPlan} />)

  expect(hasCard("task")).toBe(false)
  expect(screen.getByRole("button", { name: /^Running.*Title of current.*Blocked: Title of task/ })).toBeTruthy()
  press("1 blocked")
  expect(selectPlan).toHaveBeenCalledWith("current")
})

it.each(["full", "compact", "minimal"] as const)("names state and issue of an open plan at the detail level %s", (detail) => {
  const nodes = WORK.nodes.map((current) => current.id === "task" ? { ...current, state: "stuck" as const } : current)
  const plan = (selectedId: string | null) =>
    <PlanGraphSurface work={{ nodes }} shownPlanIds={PLAN_IDS} factsById={nodeFacts({ nodes }, [])} nowMs={0} selectedId={selectedId} onSelect={ignoreSelection} />
  zoom.detail = detail
  const { rerender } = render(plan(null))
  // Selecting a wave opens its plan, also at `minimal`, where cards have no open control
  rerender(plan("second"))

  const planButton = screen.getByText("Title of current").closest("button")
  expect(planButton).toHaveAccessibleName(/Running/)
  expect(planButton).toHaveAccessibleName(/Blocked/)
})

it("walks from the toolbar's count without selecting the only counted plan twice", () => {
  const selected: (string | null)[] = []
  const counted = (selectedId: string | null) =>
    <PlanGraphSurface work={WORK} shownPlanIds={PLAN_IDS} factsById={new Map()} nowMs={0} selectedId={selectedId} onSelect={(id) => selected.push(id)} />
  const { rerender } = render(counted(null))
  const count = () => screen.getByRole("button", { name: "1 running" })
  fireEvent.click(count())
  rerender(counted("current"))
  fireEvent.click(count())
  expect(selected).toEqual(["current"])
})

it("brings a hidden card into sight when it is selected from outside", () => {
  const nodes = [...WORK.nodes, node("wave", "ended-wave", "done", { parent: "ended" })]
  const { rerender } = render(surface({ nodes }))

  rerender(surface({ nodes }, "task"))
  expect(["current", "first", "task", "ended"].filter(hasCard)).toEqual(["current", "first", "task"])

  rerender(surface({ nodes }, "ended-wave"))
  expect(["task", "ended", "ended-wave"].filter(hasCard)).toEqual(["task", "ended", "ended-wave"])
})

it("leaves closed what the owner closed around the selected card when new work arrives", () => {
  const { rerender } = render(surface(WORK))
  rerender(surface(WORK, "task"))
  press("Close Title of first")

  rerender(surface(structuredClone(WORK), "task"))
  expect(["current", "first", "task"].filter(hasCard)).toEqual(["current", "first"])
})

it("opens nothing for a selection in a plan that is not shown", () => {
  const nodes = [...WORK.nodes, node("plan", "foreign", "done"), node("wave", "foreign-wave", "done", { parent: "foreign" })]
  const { rerender } = render(surface({ nodes }))

  rerender(surface({ nodes }, "foreign-wave"))
  expect(["current", "first", "ended", "foreign", "foreign-wave"].filter(hasCard)).toEqual(["current"])
})

it("opens and closes the waves of one plan together, also a wave of a later answer", () => {
  const wave = (id: string, plan: string) => [
    node("wave", id, "running", { parent: plan }),
    node("task", `${id}-task`, "running", { parent: id }),
  ]
  const nodes = [
    node("plan", "current", "running"), node("plan", "other", "running"),
    ...wave("first", "current"), ...wave("second", "current"), ...wave("foreign", "other"),
  ]
  const shownPlanIds = new Set(["current", "other"])
  const plans = (work: WorkGraph) =>
    <PlanGraphSurface work={work} shownPlanIds={shownPlanIds} factsById={new Map()} nowMs={0} selectedId={null} onSelect={ignoreSelection} />
  const shownTasks = () => ["first-task", "second-task", "late-task", "foreign-task"].filter(hasCard)
  const { rerender } = render(plans({ nodes }))
  press("Open Title of current")
  press("Open Title of other")

  press("Open Title of first")
  expect(shownTasks()).toEqual(["first-task", "second-task"])

  rerender(plans({ nodes: [...nodes, ...wave("late", "current")] }))
  expect(shownTasks()).toEqual(["first-task", "second-task", "late-task"])

  press("Close Title of second")
  expect(shownTasks()).toEqual([])
  expect(["first", "second", "late", "foreign"].filter(hasCard)).toEqual(["first", "second", "late", "foreign"])
})

it("loads an opened ended plan, offers another try after a failure and then opens it", async () => {
  const settled = { key: "k", span: null, tasksDone: 1, tasksTotal: 1, openPoints: 0, tokens: null, cost: null }
  const loadPlan = vi.fn(async (_planId: string) => {}).mockRejectedValueOnce(new Error("down"))
  const plans = (work: WorkGraph, settledById: Record<string, typeof settled>) =>
    <PlanGraphSurface work={work} shownPlanIds={PLAN_IDS} factsById={new Map()} nowMs={0} selectedId={null} onSelect={ignoreSelection}
      unloadedPlans={{ settledById, loadPlan }} />
  const { rerender } = render(plans(WORK, { ended: settled }))
  press("Show 1 ended plan")
  expect(loadPlan).not.toHaveBeenCalled()

  press("Open Title of ended")
  expect(screen.getByRole("status")).toHaveTextContent("Loading")
  expect(await screen.findByRole("alert")).toHaveTextContent("down")
  press("Load again: Title of ended")
  expect(loadPlan.mock.calls).toEqual([["ended"], ["ended"]])

  rerender(plans({ nodes: [...WORK.nodes, node("wave", "ended-wave", "done", { parent: "ended" })] }, {}))
  expect(hasCard("ended-wave")).toBe(true)
})

it("renders only the changed card again, for a new answer and for a card opened beside it", () => {
  const { rerender } = render(surface(WORK))
  press("Open Title of current")
  press("Open Title of first")
  renderedCardIds.length = 0

  rerender(surface(structuredClone(WORK)))
  expect(renderedCardIds).toEqual([])

  const changedNodes = structuredClone(WORK.nodes).map((current) => current.id === "task" ? { ...current, state: "done" as const } : current)
  rerender(surface({ nodes: changedNodes }))
  expect(renderedCardIds).toEqual(["task"])

  renderedCardIds.length = 0
  press("Close Title of first")
  expect(renderedCardIds).toEqual(["first"])
})

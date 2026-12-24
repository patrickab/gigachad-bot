// The surface's own state (what is open, the ended switch) against new `work` objects, as every re-read of the factory brings one.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { PlanGraphSurface } from "@/features/pi/planGraph/PlanGraphSurface"
import type { WorkGraph, WorkNode } from "agent-factory/answers"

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

const surface = (work: WorkGraph, selectedId: string | null = null) =>
  <PlanGraphSurface work={work} shownPlanIds={PLAN_IDS} factsById={new Map()} nowMs={0} selectedId={selectedId} onSelect={() => {}} />
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const hasCard = (id: string) => screen.queryByText(`Title of ${id}`) !== null

// jsdom lays nothing out and observes no sizes, and the surface waits for a box with a size
beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(800)
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(600)
})
afterEach(() => {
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
  // One card of 208 px, centred in 800 px at full size
  expect(viewport?.style.transform).toBe("translate(296px,16px) scale(1)")
})

it("drops a card that vanished from work, also when it was open and selected", () => {
  const { rerender } = render(surface(WORK, "first"))
  press("Open Title of current")
  press("Open Title of first")

  const remainingNodes = WORK.nodes.filter(({ id }) => id !== "first" && id !== "task").map((current) => ({ ...current, after: [] }))
  rerender(surface({ nodes: remainingNodes }, "first"))

  expect(["current", "first", "second", "task"].filter(hasCard)).toEqual(["current", "second"])
})

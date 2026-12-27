// What the plan graph hands to its drawing surface.
import { render } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { WorkNode } from "agent-factory/answers"

const surface = vi.hoisted(() => ({ onSelect: [] as ((id: string | null) => void)[] }))
vi.mock("../PlanGraphSurface", () => ({
  PlanGraphSurface: ({ onSelect }: { onSelect: (id: string | null) => void }) => {
    surface.onSelect.push(onSelect)
    return null
  },
}))

import { PlanGraph } from "../PlanGraph"

const plan = (title: string): WorkNode => ({ kind: "plan", id: "p", title, state: "draft", why: null, progress: null, parent: null, after: [], actions: [] })

it("keeps one function for opening cards across answers, which opens the latest node", () => {
  const onOpen = vi.fn()
  const graph = (title: string) => <PlanGraph work={{ nodes: [plan(title)] }} graphNodes={[]} shownPlanIds={new Set(["p"])} decisionsByNodeId={new Map()} selectedId={null} onOpen={(node) => onOpen(node.title)} />
  const { rerender } = render(graph("old"))
  rerender(graph("new"))
  expect(new Set(surface.onSelect).size).toBe(1)
  surface.onSelect[0]("p")
  surface.onSelect[0](null)
  expect(onOpen).toHaveBeenCalledExactlyOnceWith("new")
})

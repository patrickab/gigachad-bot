// The diagram's keys on the window stay in their own key scope: a canvas window beside the diagram never edits it, nor the other way round.
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { KeyScope } from "@/contexts/KeyScope"
import type { ArchitectureView, ArchitectureWorkspace } from "@/lib/domain/architecture"
import type { GraphFlowNode } from "../architectureFlow"
import type { DiagramGraph } from "../diagramGraph"
import { useNodeClipboard } from "../useNodeClipboard"
import { useRemoveFromViewOffer } from "../useRemoveFromViewOffer"

const graph = { nodes: [{ id: "a", position: { x: 0, y: 0 } }], edges: [] } as unknown as DiagramGraph
const graphRef = { current: graph }
const nodes = [{ id: "a", selected: true }] as unknown as GraphFlowNode[]

function Clipboard({ emit }: { emit: () => void }) {
  useNodeClipboard({ graphRef, nodes, emit, selectCopies: () => {}, topLevelDrawing: true, enabled: true })
  return null
}

it.each([false, true])("duplicates and copies only for presses in its own box (in a box: %s)", (inScope) => {
  const emit = vi.fn()
  const diagram = <><Clipboard emit={emit} /><button>own</button></>
  render(inScope ? <><KeyScope>{diagram}</KeyScope><button>other</button></> : <>{diagram}<KeyScope><button>other</button></KeyScope></>)
  // fireEvent answers false when the press was taken
  expect(fireEvent.keyDown(screen.getByText("other"), { key: "c", ctrlKey: true })).toBe(true)
  fireEvent.keyDown(screen.getByText("other"), { key: "d", ctrlKey: true })
  expect(emit).not.toHaveBeenCalled()
  fireEvent.keyDown(screen.getByText("own"), { key: "d", ctrlKey: true })
  expect(emit).toHaveBeenCalledOnce()
})

it("an Enter in a canvas window never answers the diagram's offer to delete", () => {
  const run = vi.fn()
  const view = { id: "v" } as ArchitectureView
  const workspace = { model: { elements: [{ id: "a" }] } } as unknown as ArchitectureWorkspace
  function Offer() {
    const { removeFromView } = useRemoveFromViewOffer({ run, view, workspace })
    return <button onClick={() => removeFromView(["a"])}>remove</button>
  }
  render(<><Offer /><KeyScope><textarea aria-label="note" /></KeyScope></>)
  fireEvent.click(screen.getByText("remove"))
  run.mockClear()
  fireEvent.keyDown(screen.getByLabelText("note"), { key: "Enter" })
  expect(run).not.toHaveBeenCalled()
  fireEvent.keyDown(screen.getByText("remove"), { key: "Enter" })
  expect(run).toHaveBeenCalledWith([{ op: "delete", elements: ["a"], relations: [] }])
})

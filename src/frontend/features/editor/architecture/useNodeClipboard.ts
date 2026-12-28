// Copy, paste and duplicate for the nodes of the architecture diagram.
import { useRef, type RefObject } from "react"
import { useEventListener } from "@/hooks/useEventListener"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useTabActive } from "@/contexts/TabContext"
import { isEditableTarget, isModKey } from "@/lib/utils"
import type { DiagramGraph, DiagramNode } from "./diagramGraph"
import type { GraphFlowNode } from "./architectureFlow"
import { duplicateNodes, takesNewNode } from "./graphEdits"

/** Ctrl+C, Ctrl+V and Ctrl+D on the selected nodes, while `enabled` and the tab is shown, for presses in the surface's own `KeyScope`. */
export function useNodeClipboard({ graphRef, nodes, emit, selectCopies, topLevelDrawing, enabled }: {
  graphRef: RefObject<DiagramGraph>
  nodes: readonly GraphFlowNode[]
  emit: (patch: Partial<DiagramGraph>) => void
  /** Must select these nodes, and nothing else, once the emitted graph is drawn. */
  selectCopies: (ids: ReadonlySet<string>) => void
  topLevelDrawing: boolean
  enabled: boolean
}) {
  const active = useTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  // The nodes as they were copied, whatever happens to the originals
  const clipboardRef = useRef<DiagramNode[]>([])
  useEventListener("window", "keydown", (event) => {
    if (!isModKey(event)) return
    const key = event.key.toLowerCase()
    if (key !== "d" && key !== "c" && key !== "v") return
    if (isEditableTarget(event.target) || !isOwnKeyTarget(event.target)) return
    const occupied = graphRef.current.nodes.map((node) => node.id)
    const copiesOf = (sources: readonly DiagramNode[]) =>
      duplicateNodes(sources.filter((node) => takesNewNode(node.parent, topLevelDrawing)), occupied)
    const addClones = (clones: DiagramNode[]) => {
      if (clones.length === 0) return
      emit({ nodes: [...graphRef.current.nodes, ...clones] })
      selectCopies(new Set(clones.map((clone) => clone.id)))
    }
    const selectedIds = new Set(nodes.filter((node) => node.selected).map((node) => node.id))
    const selected = graphRef.current.nodes.filter((node) => selectedIds.has(node.id))
    if (key === "d") {
      event.preventDefault()
      addClones(copiesOf(selected))
    } else if (key === "c") {
      if (selected.length === 0) return
      clipboardRef.current = selected
      event.preventDefault()
    } else if (clipboardRef.current.length > 0) {
      const clones = copiesOf(clipboardRef.current)
      // The next paste is placed beside this one
      if (clones.length > 0) clipboardRef.current = clones
      addClones(clones)
      event.preventDefault()
    }
  }, { active: enabled && active })
}

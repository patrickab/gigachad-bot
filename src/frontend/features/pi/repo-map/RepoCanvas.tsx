// The drawing of a repository's map: files and directories as nested circles with their imports, to zoom into and to select from.
"use client"

import { useEffect, useEffectEvent, useRef, type CSSProperties } from "react"
import { canvasFrame } from "@/components/ui/CenterCard"
import { useThemeName } from "@/hooks/useThemeName"
import { STATE_COLORS, STATE_ORDER } from "@/lib/repo-map/nodes"
import { mountCanvas } from "@/lib/repo-map/canvas"
import type { ExplorerEvent, MapGraph, SelectionSource } from "@/lib/domain/repoMap"
import "./repoCanvas.css"

/** What the canvas reads and hears; it draws outside React. */
class CanvasFeed {
  readonly state: { graph: MapGraph | null; selectedId: string | null } = { graph: null, selectedId: null }
  /** What the canvas asked for last, until a selection arrives: the camera moves for every selection but its own. */
  private requested: { id: string | null; source: SelectionSource } | null = null
  onSelect: (id: string | null) => void = () => {}
  private readonly listeners = new Set<(event: ExplorerEvent) => void>()

  subscribe(listener: (event: ExplorerEvent) => void): () => void {
    this.listeners.add(listener)
    return () => void this.listeners.delete(listener)
  }

  select(id: string | null, source: SelectionSource) {
    this.requested = { id, source }
    this.onSelect(id)
  }

  send(event: ExplorerEvent) {
    for (const listener of this.listeners) listener(event)
  }

  showGraph(graph: MapGraph) {
    if (graph === this.state.graph) return
    const isReload = this.state.graph !== null
    this.state.graph = graph
    this.send({ kind: "graph", isReload })
  }

  showSelection(selectedId: string | null) {
    if (selectedId === this.state.selectedId) return
    this.state.selectedId = selectedId
    const source = this.requested?.id === selectedId ? this.requested.source : "tree"
    this.requested = null
    this.send({ kind: "selection", source })
  }
}

const STATE_VARIABLES = Object.fromEntries(STATE_ORDER.map((state) => [`--state-${state}-color`, STATE_COLORS[state]])) as CSSProperties
const STATE_CLASSES = "[&_.state-stale]:[--state-color:var(--state-stale-color)] [&_.state-check]:[--state-color:var(--state-check-color)] [&_.state-unexplored]:[--state-color:var(--state-unexplored-color)] [&_.state-current]:[--state-color:var(--state-current-color)]"

interface RepoCanvasProps {
  graph: MapGraph
  selectedId: string | null
  /** A hidden canvas keeps its selection and place. */
  isShown: boolean
  onSelect: (id: string | null) => void
}

export function RepoCanvas({ graph, selectedId, isShown, onSelect }: RepoCanvasProps) {
  const region = useRef<HTMLDivElement>(null)
  const feed = useRef<CanvasFeed>(null)
  const theme = useThemeName()
  const select = useEffectEvent(onSelect)

  useEffect(() => {
    const canvasFeed = new CanvasFeed()
    canvasFeed.onSelect = (id) => select(id)
    feed.current = canvasFeed
    const box = region.current!
    return mountCanvas(box, canvasFeed, { frameOf: () => canvasFrame(box) })
  }, [])
  // Before the graph, so that the first camera frames the selection
  useEffect(() => { if (isShown) feed.current?.showSelection(selectedId) }, [selectedId, isShown])
  useEffect(() => feed.current?.showGraph(graph), [graph])
  useEffect(() => feed.current?.send({ kind: "theme" }), [theme])

  return <div ref={region} role="group" aria-label={`Graph of ${graph.repository}`} style={STATE_VARIABLES} className={`repo-canvas min-h-0 flex-1 ${STATE_CLASSES}`} />
}

// Tests which selections move the camera of the map's drawing: all but its own.
import { expect, it, vi } from "vitest"
import { render } from "@testing-library/react"
import type { ExplorerEvent, MapGraph, SelectionSource } from "@/lib/domain/repoMap"

interface Host { subscribe: (listener: (event: ExplorerEvent) => void) => () => void; select: (id: string | null, source: SelectionSource) => void }
const mounted = vi.hoisted(() => ({ host: null as unknown }))
vi.mock("@/lib/repo-map/canvas", () => ({ mountCanvas: (_region: HTMLElement, host: unknown) => { mounted.host = host; return () => {} } }))

import { RepoCanvas } from "../RepoCanvas"

const GRAPH: MapGraph = { repository: "repo", parseErrorFileCount: 0, viewsHash: "1", edges: [], nodes: [] }

it("does not take a selection from elsewhere for the canvas's own after a click that changed nothing", () => {
  const canvas = (selectedId: string | null) => <RepoCanvas graph={GRAPH} selectedId={selectedId} isShown onSelect={() => {}} />
  const { rerender } = render(canvas(null))
  const host = mounted.host as Host
  const sources: SelectionSource[] = []
  host.subscribe((event) => { if (event.kind === "selection") sources.push(event.source) })

  host.select(null, "canvas")
  rerender(canvas("picked-in-tree.ts"))
  host.select("picked-in-canvas.ts", "canvas")
  rerender(canvas("picked-in-canvas.ts"))
  expect(sources).toEqual(["tree", "canvas"])
})

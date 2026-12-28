// A `.c4` file's view of the project's architecture, kept current with other devices and the disk, and the writes to it.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { announceFileChange, applyArchitectureOperations, subscribeToChanges, architectureResource } from "@/lib/client"
import type { ArchitectureOperation, ArchitectureWorkspace } from "@/lib/domain/architecture"
import { useQuietResource } from "@/hooks/useResource"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { errorMessage } from "@/lib/utils"
import { diffGraph, graphFromView, growFrames, type DiagramGraph, type DiagramNode } from "./diagramGraph"

export type Mutate = (write: () => Promise<ArchitectureWorkspace>) => Promise<ArchitectureWorkspace>
const queues = new Map<string, Promise<unknown>>()

/**
 * A `.c4` file of a project's architecture with the view it opens in and that view's graph; a module opens its system's view.
 * The project's writes, from all its windows, run one at a time. An edit shows at once, and `error` says why the server refused it.
 */
export function useArchitectureView(slug: string, file: string) {
  const workspace = useQuietResource(architectureResource(slug), false) ?? null
  const [writeError, setWriteError] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<DiagramNode[]>([])
  const [optimistic, setOptimistic] = useState<DiagramGraph | null>(null)
  const inFlightRef = useRef(0)
  // The model changed elsewhere during a write, whose answer may predate that change.
  const remoteRef = useRef(false)

  const mutate: Mutate = useCallback((write) => {
    inFlightRef.current += 1
    const result = (queues.get(slug) ?? Promise.resolve()).then(async () => {
      try {
        const next = await write()
        architectureResource(slug).set(next)
        if (remoteRef.current) architectureResource(slug).invalidate()
        return next
      } finally {
        remoteRef.current = false
        inFlightRef.current -= 1
        // An earlier answer must not wipe a later edit's preview
        if (inFlightRef.current === 0) setOptimistic(null)
      }
    })
    queues.set(slug, result.catch(() => undefined))
    return result
  }, [slug])

  const read = useCallback(() => {
    architectureResource(slug).load()
      .then(() => setLoadError(null), (cause: unknown) => setLoadError(errorMessage(cause, "Could not load the architecture")))
  }, [slug])

  useResetOnChange(slug, () => {
    setWriteError(null)
    setLoadError(null)
  })
  useEffect(() => { if (architectureResource(slug).get() === undefined) read() }, [slug, read])

  const readChange = useCallback(() => {
    remoteRef.current ||= inFlightRef.current > 0
    // A read already under way may predate the change
    architectureResource(slug).invalidate()
    read()
  }, [slug, read])

  useEffect(() => subscribeToChanges((event) => {
    if (event.resource_kind !== "document" || !event.resource_key.startsWith(`graph/${slug}/`)) return
    readChange()
  }), [slug, readChange])

  // A linked folder's sources also change on disk (an agent, git), which no change event reports.
  const folder = workspace?.folder ?? null
  useFollowFiles([], () => {
    readChange()
    if (file) announceFileChange(`graph/${slug}/${file}`)
  }, folder === null ? [] : [folder])

  const entry = useMemo(() => workspace?.model.tree.find((candidate) => candidate.path === file) ?? null, [workspace, file])
  const view = useMemo(() => workspace?.model.views.find((candidate) => candidate.id === entry?.view) ?? null, [workspace, entry])

  // Drafts and the preview belong to the view they were made on; two projects may have views of one id.
  useResetOnChange(view && `${slug}/${view.id}`, () => {
    setDrafts([])
    setOptimistic(null)
  })

  const serverGraph = useMemo(() => view ? graphFromView(view) : null, [view])
  const graph = useMemo(() => {
    const raw = optimistic ?? (serverGraph && { ...serverGraph, nodes: [...serverGraph.nodes, ...drafts] })
    return raw && { ...raw, nodes: growFrames(raw.nodes) }
  }, [optimistic, serverGraph, drafts])
  const graphRef = useRef(graph)
  useLayoutEffect(() => { graphRef.current = graph }, [graph])

  const enqueue = useCallback((write: () => Promise<ArchitectureWorkspace>) => {
    mutate(write).catch((cause: unknown) => setWriteError(errorMessage(cause, "The architecture could not be changed")))
  }, [mutate])

  const run = useCallback((ops: ArchitectureOperation[]) => {
    if (ops.length === 0) return
    setWriteError(null)
    enqueue(() => applyArchitectureOperations(slug, ops, file))
  }, [enqueue, slug, file])

  const onChange = useCallback((next: DiagramGraph) => {
    const before = graphRef.current
    if (!before || !view || !workspace) return
    const change = diffGraph(before, next, view.id, workspace.model.kinds)
    if (change.rejected) { setWriteError(change.rejected); return }
    setDrafts(change.drafts)
    if (change.ops.length === 0) {
      // The preview of a write under way hides `drafts`, so it has to show the new draft itself.
      setOptimistic((current) => current && next)
      return
    }
    setWriteError(null)
    setOptimistic(next)
    enqueue(() => applyArchitectureOperations(slug, change.ops, file))
  }, [enqueue, slug, file, view, workspace])

  // Saves LikeC4's layout the first time an editable view is drawn, so that a later edit, which lays out anew, moves nothing the
  // user has seen. A saved layout that cannot be read is left alone.
  const hasUnreadableLayout = workspace?.model.unreadableLayouts?.some((layout) => layout.view === view?.id) ?? false
  const pinnedRef = useRef(new Set<string>())
  useEffect(() => {
    if (!view?.editable || view.manual || hasUnreadableLayout || pinnedRef.current.has(view.id)) return
    pinnedRef.current.add(view.id)
    run([{ op: "layout", view: view.id, nodes: {}, edges: {} }])
  }, [run, view, hasUnreadableLayout])

  return { workspace, entry, view, graph, error: writeError ?? loadError, onChange, run, mutate }
}

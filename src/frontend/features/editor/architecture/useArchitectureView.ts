// A `.c4` file's view of the project's shared architecture workspace, and the ordered, server-validated writes to it.
// - A change in a linked folder reads the model again and announces the file, so an open editor of its text follows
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
 * A `.c4` file of a project's architecture, drawn through the view it opens
 * in: a system's own `view x of x`, its system's view for a module, or a
 * saved view. Every window of a project shows its one shared workspace. The project's writes, from all its windows, run one at a time in order; each
 * write is validated by the server against the model as it is then, so a
 * stale edit is refused with a reason instead of overwriting newer work.
 */
export function useArchitectureView(slug: string, file: string) {
  const workspace = useQuietResource(architectureResource(slug), false) ?? null
  // A refused edit, cleared by the next one; and a failed read, cleared by the next successful read.
  const [error, setError] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<DiagramNode[]>([])
  const [optimistic, setOptimistic] = useState<DiagramGraph | null>(null)
  const inFlightRef = useRef(0)
  // The model changed elsewhere during a write, whose answer may predate that change.
  const remoteRef = useRef(false)

  // Queues a write; its answer, the whole workspace, replaces the one every window of the project shows.
  // A failure rejects with the server's reason, which the caller shows.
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
        // Only once the queue drains: an earlier answer must not wipe a later edit's preview.
        if (inFlightRef.current === 0) setOptimistic(null)
      }
    })
    queues.set(slug, result.catch(() => undefined))
    return result
  }, [slug])

  // Join the project's read, which windows reading in one task share; a write during it is never replaced by its answer.
  const read = useCallback(() => {
    architectureResource(slug).load()
      .then(() => setLoadError(null), (cause: unknown) => setLoadError(errorMessage(cause, "Could not load the architecture")))
  }, [slug])

  // Another file's project starts with no refusal or load failure.
  useResetOnChange(slug, () => {
    setError(null)
    setLoadError(null)
  })
  // A window opening on a project another window already shows reads nothing.
  useEffect(() => { if (architectureResource(slug).get() === undefined) read() }, [slug, read])

  const readChange = useCallback(() => {
    remoteRef.current ||= inFlightRef.current > 0
    read()
  }, [read])

  // `watchDocumentLists` reads the model again on another device's change; the window joins that read to show its failure.
  useEffect(() => subscribeToChanges((event) => {
    if (event.resource_kind !== "document" || !event.resource_key.startsWith(`graph/${slug}/`)) return
    readChange()
  }), [slug, readChange])

  // A linked folder's sources also change on disk (an agent, git), which no change event reports.
  const folder = workspace?.folder ?? null
  useFollowFiles([], () => {
    architectureResource(slug).invalidate()
    readChange()
    if (file) announceFileChange(`graph/${slug}/${file}`)
  }, folder === null ? [] : [folder])

  // How the tree lists `file`, and the view it opens in (a module opens its system's).
  const entry = useMemo(() => workspace?.model.tree.find((candidate) => candidate.path === file) ?? null, [workspace, file])
  const view = useMemo(() => workspace?.model.views.find((candidate) => candidate.id === entry?.view) ?? null, [workspace, entry])

  // Drafts and the preview belong to the view they were made on; two projects may have views of one id.
  useResetOnChange(view && `${slug}/${view.id}`, () => {
    setDrafts([])
    setOptimistic(null)
  })

  const serverGraph = useMemo(() => view ? graphFromView(view) : null, [view])
  // What the surface draws: the server's view, untitled drafts, and any edit still in flight.
  const graph = useMemo(() => {
    const raw = optimistic ?? (serverGraph && { ...serverGraph, nodes: [...serverGraph.nodes, ...drafts] })
    return raw && { ...raw, nodes: growFrames(raw.nodes) }
  }, [optimistic, serverGraph, drafts])
  const graphRef = useRef(graph)
  useLayoutEffect(() => { graphRef.current = graph }, [graph])

  // A write from the diagram, whose refusal the window shows.
  const enqueue = useCallback((write: () => Promise<ArchitectureWorkspace>) => {
    mutate(write).catch((cause: unknown) => setError(errorMessage(cause, "The architecture could not be changed")))
  }, [mutate])

  // Runs operations the surface cannot express, e.g. adding to or removing from the view.
  const run = useCallback((ops: ArchitectureOperation[]) => {
    if (ops.length === 0) return
    setError(null)
    enqueue(() => applyArchitectureOperations(slug, ops, file))
  }, [enqueue, slug, file])

  const onChange = useCallback((next: DiagramGraph) => {
    const before = graphRef.current
    if (!before || !view || !workspace) return
    // A node drawn outside every element belongs to the view's scope (`view x of x`); the server knows that.
    const change = diffGraph(before, next, view.id, workspace.model.kinds)
    if (change.rejected) { setError(change.rejected); return }
    setDrafts(change.drafts)
    if (change.ops.length === 0) {
      // The preview of a write under way hides `drafts`, so it has to show the new draft itself.
      setOptimistic((current) => current && next)
      return
    }
    setError(null)
    setOptimistic(next)
    enqueue(() => applyArchitectureOperations(slug, change.ops, file))
  }, [enqueue, slug, file, view, workspace])

  // Save LikeC4's layout the first time an editable view is drawn, so later
  // model edits (which re-run that layout) never move what the user has already seen.
  // A layout that cannot be read takes no positions, so it is left alone.
  const hasUnreadableLayout = workspace?.model.unreadableLayouts?.some((layout) => layout.view === view?.id) ?? false
  const pinnedRef = useRef(new Set<string>())
  useEffect(() => {
    if (!view?.editable || view.manual || hasUnreadableLayout || pinnedRef.current.has(view.id)) return
    pinnedRef.current.add(view.id)
    run([{ op: "layout", view: view.id, nodes: {}, edges: {} }])
  }, [run, view, hasUnreadableLayout])

  return { workspace, entry, view, graph, error: error ?? loadError, onChange, run, mutate }
}

// What the repo map tells of one file or directory, as one block of Markdown whose lines open the nodes they name.
"use client"

import { useCallback, useMemo, useState } from "react"
import { MarkdownBlock } from "@/components/content/MarkdownBlock"
import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryNote, LibraryPageHead, LibraryScroll } from "@/components/ui/Library"
import { useLoaded } from "@/hooks/useLoaded"
import { readRepoMapPage } from "@/lib/client"
import { STATE_COLORS, STATE_LABELS } from "@/lib/repo-map/nodes"
import type { FileState, NodePage } from "@/lib/domain/repoMap"
import { errorMessage } from "@/lib/utils"
import { nodePageMarkdown } from "./nodePageMarkdown"
import { useRepoGraph } from "./repoGraphs"

type OpenNode = (id: string) => void

/** Only what needs attention is marked. */
export function StateDot({ state }: { state: FileState }) {
  if (state === "current") return null
  return <span role="img" aria-label={STATE_LABELS[state]} title={STATE_LABELS[state]} className="inline-block h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: STATE_COLORS[state] }} />
}

const stateOf = (page: NodePage): FileState => page.kind === "file" ? page.status.state : page.state

/** The page of a node, read again with every change of the map; the one before stays until the new one arrived. */
function useNodePage(repository: string, nodeId: string, isShown: boolean): { page: NodePage | undefined; error: unknown } {
  const { graph, error: graphError } = useRepoGraph(repository, isShown)
  const isGraphSettled = graph !== null || graphError !== null
  // eslint-disable-next-line react-hooks/exhaustive-deps -- a new graph means a changed map
  const readPage = useCallback((id: string) => readRepoMapPage(repository, id), [repository, graph])
  const { value: page, error } = useLoaded(isGraphSettled ? nodeId : null, readPage)
  const [held, setHeld] = useState<{ repository: string; nodeId: string; page: NodePage } | null>(null)
  if (page !== undefined && page !== held?.page) setHeld({ repository, nodeId, page })
  const isHeldPageOfNode = held?.repository === repository && held.nodeId === nodeId
  return { page: page ?? (isHeldPageOfNode ? held.page : undefined), error }
}

/** `onOpen` gets a node id: a file's path or a directory's with a trailing "/". */
export function RepoNodePage({ repository, nodeId, isShown, onOpen, onOpenFile }: {
  repository: string
  nodeId: string
  isShown: boolean
  onOpen: OpenNode
  onOpenFile: (path: string) => void
}) {
  const { page, error } = useNodePage(repository, nodeId, isShown)
  const state = page && stateOf(page)
  const source = useMemo(() => page && nodePageMarkdown(repository, page), [repository, page])
  const isLineOpenable = (line: number) => source?.nodeIdsByLine.has(line) ?? false
  const openLine = (line: number) => {
    const linkedId = source?.nodeIdsByLine.get(line)
    if (linkedId !== undefined) onOpen(linkedId)
  }
  return (
    <article aria-label={nodeId} className="flex min-h-0 flex-1 flex-col">
      <LibraryPageHead place={state && <span className="flex items-center gap-1.5"><StateDot state={state} />{state !== "current" && STATE_LABELS[state]}</span>}
        actions={page?.kind === "file" && <button type="button" onClick={() => onOpenFile(page.path)} className="px-1.5 text-[11px] font-medium text-ink-subtle hover:text-ink">Open file</button>} />
      <LibraryScroll>
        {error !== null && <ErrorText className="px-2">The page could not be read: {errorMessage(error, "unknown error")}</ErrorText>}
        {error === null && !page && <LibraryNote>Loading…</LibraryNote>}
        {source && <MarkdownBlock text={source.text} onOpenLine={openLine} isLineOpenable={isLineOpenable} />}
      </LibraryScroll>
    </article>
  )
}

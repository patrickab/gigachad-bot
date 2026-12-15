// The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map
// (`map.agentView`, ./mapAgentView), as a tree of its directories in the shared file tree.
// - Top: the total and always-loaded tokens and the role switch (Orchestrator / Coder); each switch reads the answer again
// - A folder shows the subtotal of every part below it; a part shows its own tokens and "always loaded" or "on demand"
// - A directory with one part and no subdirectory is a single row; clicking a part row unfolds its text below it
"use client"

import { useCallback, useState } from "react"
import type { MapAgentView, MapViewPart, MapViewRole } from "agent-factory/answers"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { usePathTree } from "@/components/ui/file-tree/useFileTree"
import { PillTabs } from "@/components/ui/PillTabs"
import { useLoaded } from "@/hooks/useLoaded"
import { errorMessage } from "@/lib/utils"
import { formatCount } from "./contextUsage"
import { mapDirectoryTree, readMapAgentView, type MapDirectoryNode } from "./mapAgentView"

const ROLE_OPTIONS: readonly { value: MapViewRole; label: string }[] = [
  { value: "orchestrator", label: "Orchestrator" },
  { value: "coder", label: "Coder" },
]
const KIND_LABELS: Record<MapViewPart["kind"], string> = { always: "always loaded", "on-demand": "on demand" }
/** A directory's own view inside its folder row. */
const OWN_VIEW_LABEL = "this directory"

const lastSegment = (path: string): string => path.slice(path.lastIndexOf("/") + 1)

function TokenMeta({ tokens, kind }: { tokens: number; kind?: MapViewPart["kind"] }) {
  return <>
    {kind !== undefined && <span className="text-ink-faint">{KIND_LABELS[kind]}</span>}
    <span className="text-ink-muted">{formatCount(tokens)}</span>
  </>
}

/** Builds the file-tree rows of a map tree; `openPartNames` holds the parts whose text shows. */
function treeItems(root: MapDirectoryNode, openPartNames: ReadonlySet<string>, togglePart: (name: string) => void): FileTreeItem[] {
  const partItem = (part: MapViewPart, label: string): FileTreeItem => {
    const isOpen = openPartNames.has(part.name)
    return {
      id: `part:${part.name}`, label, type: "element", isActive: isOpen,
      meta: <TokenMeta tokens={part.tokens} kind={part.kind} />,
      onSelect: () => togglePart(part.name),
      detail: isOpen ? <div className="py-2 text-sm"><LaTeXMarkdown content={part.text} /></div> : undefined,
    }
  }
  const directoryItem = (node: MapDirectoryNode): FileTreeItem => {
    const label = `${lastSegment(node.path)}/`
    const isSinglePart = node.children.length === 0 && node.parts.length === 1
    if (isSinglePart) return partItem(node.parts[0], label)
    return {
      id: node.path, label, type: "folder", meta: <TokenMeta tokens={node.tokens} />,
      children: [...node.parts.map((part) => partItem(part, OWN_VIEW_LABEL)), ...node.children.map(directoryItem)],
    }
  }
  return [...root.parts.map((part) => partItem(part, part.name)), ...root.children.map(directoryItem)]
}

function MapTree({ view }: { view: MapAgentView }) {
  const controller = usePathTree()
  const [openPartNames, setOpenPartNames] = useState<ReadonlySet<string>>(() => new Set())
  const togglePart = (name: string) => setOpenPartNames((names) => {
    const toggled = new Set(names)
    if (toggled.has(name)) toggled.delete(name)
    else toggled.add(name)
    return toggled
  })
  const items = treeItems(mapDirectoryTree(view.parts), openPartNames, togglePart)
  return <FileTree items={items} controller={controller} label="Map" />
}

/** What an agent of the chosen role loads of `repo`'s map, read on mount and on each role switch. */
export function FactoryDocs({ repo }: { repo: string }) {
  const [role, setRole] = useState<MapViewRole>("orchestrator")
  const readView = useCallback((viewRole: MapViewRole) => readMapAgentView(repo, viewRole), [repo])
  const { value: view, error } = useLoaded(role, readView)
  return (
    <div className="flex min-w-0 flex-col gap-2 font-sans">
      <div className="flex flex-wrap items-center justify-between gap-2 px-2 pt-1">
        <p className="text-xs text-ink-muted">
          {view ? `${formatCount(view.totalTokens)} tokens · ${formatCount(view.alwaysTokens)} always loaded` : "\u00a0"}
        </p>
        <PillTabs options={ROLE_OPTIONS} value={role} onChange={setRole} />
      </div>
      {error !== null && <ErrorText className="px-2">The map could not be read: {errorMessage(error, "unknown error")}</ErrorText>}
      {error === null && view === undefined && <p className="px-2 py-1 text-xs text-ink-faint">Loading the map…</p>}
      {view?.note !== undefined && <p className="px-2 py-1 text-xs text-ink-faint">{view.note}</p>}
      {view !== undefined && <MapTree view={view} />}
    </div>
  )
}

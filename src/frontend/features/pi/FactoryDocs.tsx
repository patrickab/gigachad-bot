// The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map
// (`map.agentView`, ./mapAgentView), as a tree of its directories in the Plans tab's tree look (components/ui/TreeGuides).
// - Top: the total and always-loaded tokens and the role switch (Orchestrator / Coder); each switch reads the answer again
// - The tree's root row is the repository, open at start; every other row starts closed
// - A folder shows the subtotal of every part below it; a part shows its own tokens and "always loaded" or "on demand",
//   both in right-aligned meta columns under a header naming them
// - A directory with one part and no subdirectory is a single row; opening a part shows its text below it as Markdown
//   (Neovim cannot show in-memory text read-only, and the parts are no files on disk)
"use client"

import { useCallback, useState } from "react"
import type { MapAgentView, MapViewPart, MapViewRole } from "agent-factory/answers"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillTabs } from "@/components/ui/PillTabs"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX, TREE_ROW, TreeChevron, TreeContinuingGuides, TreeLead, TreeMark, TreeMeta,
  childPlacement, textStartPx, type Placement, type TreeMetaColumn,
} from "@/components/ui/TreeGuides"
import { useLoaded } from "@/hooks/useLoaded"
import { cn, errorMessage } from "@/lib/utils"
import { formatCount } from "./contextUsage"
import { mapDirectoryTree, readMapAgentView, type MapDirectoryNode } from "./mapAgentView"

const ROLE_OPTIONS: readonly { value: MapViewRole; label: string }[] = [
  { value: "orchestrator", label: "Orchestrator" },
  { value: "coder", label: "Coder" },
]
const KIND_LABELS: Record<MapViewPart["kind"], string> = { always: "always loaded", "on-demand": "on demand" }
/** A directory's own view inside its folder row. */
const OWN_VIEW_LABEL = "this directory"
const META_COLUMNS: readonly TreeMetaColumn<"kind" | "tokens">[] = [
  { key: "kind", header: "loaded", chars: 14 },
  { key: "tokens", header: "tokens", chars: 7 },
]
const ROOT_ID = "directory:"

const lastSegment = (path: string): string => path.slice(path.lastIndexOf("/") + 1)

/** One row of the map tree: a folder with its subtotal, or a part with its kind and text. */
interface MapEntry {
  id: string
  label: string
  tokens: number
  kind?: MapViewPart["kind"]
  text?: string
  children: MapEntry[]
}

function partEntry(part: MapViewPart, label: string): MapEntry {
  return { id: `part:${part.name}`, label, tokens: part.tokens, kind: part.kind, text: part.text, children: [] }
}

function directoryEntry(node: MapDirectoryNode): MapEntry {
  const label = `${lastSegment(node.path)}/`
  const isSinglePart = node.children.length === 0 && node.parts.length === 1
  if (isSinglePart) return partEntry(node.parts[0], label)
  const children = [...node.parts.map((part) => partEntry(part, OWN_VIEW_LABEL)), ...node.children.map(directoryEntry)]
  return { id: `directory:${node.path}`, label, tokens: node.tokens, children }
}

/** The map as one entry for the repository: its own parts under their names, then its directories. */
function rootEntry(repo: string, root: MapDirectoryNode): MapEntry {
  const children = [...root.parts.map((part) => partEntry(part, part.name)), ...root.children.map(directoryEntry)]
  return { id: ROOT_ID, label: `${lastSegment(repo)}/`, tokens: root.tokens, children }
}

/** A part's text under its row, with the guides of the levels above running through it. */
function PartText({ placement, text }: { placement: Placement; text: string }) {
  return (
    <div className="relative">
      <TreeContinuingGuides continues={childPlacement(placement, true).continues} />
      <div className="py-1 pr-2 text-xs text-ink-muted" style={{ paddingLeft: textStartPx(placement.depth + 1) }}>
        <LaTeXMarkdown content={text} compact />
      </div>
    </div>
  )
}

/** An entry's row, then while open its text or its children. */
function MapRows({ entry, placement, openIds, onToggle }: {
  entry: MapEntry
  placement: Placement
  openIds: ReadonlySet<string>
  onToggle: (id: string) => void
}) {
  const isOpen = openIds.has(entry.id)
  const isExpandable = entry.children.length > 0 || entry.text !== undefined
  const hasChildrenShown = isOpen && entry.children.length > 0
  const metaTexts = { kind: entry.kind === undefined ? "" : KIND_LABELS[entry.kind], tokens: formatCount(entry.tokens) }
  return (
    <>
      <button type="button" data-row="" aria-expanded={isExpandable ? isOpen : undefined} onClick={() => onToggle(entry.id)}
        className={cn(TREE_ROW, "flex items-center")} style={{ height: TREE_LINE_HEIGHT_PX }}>
        <TreeLead placement={placement} hasChildrenShown={hasChildrenShown}
          mark={isExpandable && <TreeMark depth={placement.depth}><TreeChevron isOpen={isOpen} /></TreeMark>} />
        <span className={cn(TREE_LABEL_TEXT, "min-w-0 flex-1 text-ink-muted")} style={{ paddingLeft: textStartPx(placement.depth + 1) }}>
          {entry.label}
        </span>
        <TreeMeta columns={META_COLUMNS} texts={metaTexts} cell="meta" />
      </button>
      {isOpen && entry.text !== undefined && <PartText placement={placement} text={entry.text} />}
      {hasChildrenShown && entry.children.map((child, index) => (
        <MapRows key={child.id} entry={child} placement={childPlacement(placement, index === entry.children.length - 1)}
          openIds={openIds} onToggle={onToggle} />
      ))}
    </>
  )
}

function MapTree({ view }: { view: MapAgentView }) {
  const [openIds, setOpenIds] = useState<ReadonlySet<string>>(() => new Set([ROOT_ID]))
  const toggle = (id: string) => setOpenIds((ids) => {
    const toggled = new Set(ids)
    if (toggled.has(id)) toggled.delete(id)
    else toggled.add(id)
    return toggled
  })
  const root = rootEntry(view.repo, mapDirectoryTree(view.parts))
  return (
    <div role="group" aria-label="Map" className="flex min-w-0 flex-col px-1">
      <div className="flex justify-end"><TreeMeta columns={META_COLUMNS} cell="meta-header" /></div>
      <MapRows entry={root} placement={ROOT_PLACEMENT} openIds={openIds} onToggle={toggle} />
    </div>
  )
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

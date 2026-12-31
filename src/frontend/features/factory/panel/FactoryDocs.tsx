// What an agent of the chosen role loads of the repository's map: a directory tree with token counts, and the text of one part.
"use client"

import { useState } from "react"
import type { MapAgentView, MapViewPart, MapViewRole } from "agent-factory/answers"
import { MarkdownBlock } from "@/components/content/MarkdownBlock"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillTabs } from "@/components/ui/PillTabs"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX, TREE_ROW, TreeChevron, TreeLead, TreeMark, TreeMetaHeaders,
  TreeMetaValues, childPlacement, textStartPx, type Placement, type TreeMetaColumn,
} from "@/components/ui/TreeGuides"
import { useQuietResourceState, useResourceOnMount } from "@/hooks/useResource"
import { baseName } from "@/lib/paths"
import { cn, formatCount, toggled } from "@/lib/utils"
import { mapAgentViewResource, mapDirectoryTree, type MapDirectoryNode } from "./mapAgentView"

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

/** A folder with the tokens of all below it, or a part, which has a `kind`. */
interface MapEntry {
  id: string
  label: string
  tokens: number
  kind?: MapViewPart["kind"]
  /** The name of the part. */
  part?: string
  children: MapEntry[]
}

function partEntry(part: MapViewPart, label: string): MapEntry {
  return { id: `part:${part.name}`, label, tokens: part.tokens, kind: part.kind, part: part.name, children: [] }
}

function directoryEntry(node: MapDirectoryNode): MapEntry {
  const label = `${baseName(node.path)}/`
  const isSinglePart = node.children.length === 0 && node.parts.length === 1
  if (isSinglePart) return partEntry(node.parts[0], label)
  const children = [...node.parts.map((part) => partEntry(part, OWN_VIEW_LABEL)), ...node.children.map(directoryEntry)]
  return { id: `directory:${node.path}`, label, tokens: node.tokens, children }
}

function rootEntry(repo: string, root: MapDirectoryNode): MapEntry {
  const children = [...root.parts.map((part) => partEntry(part, part.name)), ...root.children.map(directoryEntry)]
  return { id: ROOT_ID, label: `${baseName(repo)}/`, tokens: root.tokens, children }
}

function MapRows({ entry, placement, openIds, shownPart, onToggle, onOpenPart }: {
  entry: MapEntry
  placement: Placement
  openIds: ReadonlySet<string>
  shownPart: string | null
  onToggle: (id: string) => void
  onOpenPart: (name: string) => void
}) {
  const isOpen = openIds.has(entry.id)
  const isExpandable = entry.children.length > 0
  const { part } = entry
  const hasChildrenShown = isOpen && entry.children.length > 0
  const metaTexts = { kind: entry.kind === undefined ? "" : KIND_LABELS[entry.kind], tokens: formatCount(entry.tokens) }
  return (
    <>
      <button type="button" data-row="" aria-expanded={isExpandable ? isOpen : undefined} aria-current={part !== undefined && part === shownPart ? true : undefined} onClick={() => part === undefined ? onToggle(entry.id) : onOpenPart(part)}
        className={cn(TREE_ROW, "flex items-center")} style={{ height: TREE_LINE_HEIGHT_PX }}>
        <TreeLead placement={placement} hasChildrenShown={hasChildrenShown}
          mark={isExpandable && <TreeMark depth={placement.depth}><TreeChevron isOpen={isOpen} /></TreeMark>} />
        <span className={cn(TREE_LABEL_TEXT, "min-w-0 flex-1 text-ink-muted")} style={{ paddingLeft: textStartPx(placement.depth + 1) }}>
          {entry.label}
        </span>
        <TreeMetaValues columns={META_COLUMNS} texts={metaTexts} cell="meta" />
      </button>
      {hasChildrenShown && entry.children.map((child, index) => (
        <MapRows key={child.id} entry={child} placement={childPlacement(placement, index === entry.children.length - 1)}
          openIds={openIds} shownPart={shownPart} onToggle={onToggle} onOpenPart={onOpenPart} />
      ))}
    </>
  )
}

interface PartSelection {
  /** Name of the part shown beside the tree, null for none. */
  shownPart: string | null
  onOpenPart: (name: string) => void
}

function MapTree({ view, ...selection }: { view: MapAgentView } & PartSelection) {
  const [openIds, setOpenIds] = useState<ReadonlySet<string>>(() => new Set([ROOT_ID]))
  const toggle = (id: string) => setOpenIds((ids) => toggled(ids, id))
  const root = rootEntry(view.repo, mapDirectoryTree(view.parts))
  return (
    <div role="group" aria-label="Map" className="flex min-w-0 flex-col px-1">
      <div className="flex justify-end"><TreeMetaHeaders columns={META_COLUMNS} cell="meta-header" /></div>
      <MapRows entry={root} placement={ROOT_PLACEMENT} openIds={openIds} onToggle={toggle} {...selection} />
    </div>
  )
}

function AgentMap({ view, error, ...selection }: { view: MapAgentView | undefined; error: string | null } & PartSelection) {
  if (error !== null) return <ErrorText className="px-2">The map could not be read: {error}</ErrorText>
  if (view === undefined) return <p className="px-2 py-1 text-xs text-ink-faint">Loading the map…</p>
  return (
    <>
      {view.note !== undefined && <p className="px-2 py-1 text-xs text-ink-faint">{view.note}</p>}
      <MapTree view={view} {...selection} />
    </>
  )
}

/** `onOpenPart` gets the role whose view holds the part. */
export function FactoryDocs({ repo, shownPart, onOpenPart }: { repo: string; shownPart: string | null; onOpenPart: (role: MapViewRole, name: string) => void }) {
  const [role, setRole] = useState<MapViewRole>("orchestrator")
  const { value: view, error } = useResourceOnMount(mapAgentViewResource(repo, role))
  return (
    <div className="flex min-w-0 flex-col gap-2 font-sans">
      <div className="flex flex-wrap items-center justify-between gap-2 px-2 pt-1">
        <p className="text-xs text-ink-muted">
          {view ? `${formatCount(view.totalTokens)} tokens · ${formatCount(view.alwaysTokens)} always loaded` : "\u00a0"}
        </p>
        <PillTabs options={ROLE_OPTIONS} value={role} onChange={setRole} />
      </div>
      <AgentMap view={view} error={error} shownPart={shownPart} onOpenPart={(name) => onOpenPart(role, name)} />
    </div>
  )
}

/** The text of one part, as the agent reads it; `name` "" stands for the first. */
export function FactoryDocPart({ repo, role, name }: { repo: string; role: MapViewRole; name: string }) {
  const { value: view, error } = useQuietResourceState(mapAgentViewResource(repo, role))
  const part = name === "" ? view?.parts[0] : view?.parts.find((candidate) => candidate.name === name)
  return (
    <article aria-label={name} className="min-h-0 flex-1 overflow-y-auto p-6 scrollbar-thin">
      <div className="mx-auto max-w-3xl">
        {error !== null && <ErrorText>The map could not be read: {error}</ErrorText>}
        {error === null && !part && <p className="text-xs text-ink-faint">{view ? "The map no longer holds this part." : "Loading…"}</p>}
        {part && <MarkdownBlock text={part.text} />}
      </div>
    </article>
  )
}

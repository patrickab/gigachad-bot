// The left sidebar of the repo map: a switch over the file tree with its search, the pages of the docs and what agents read.
"use client"

import { useDeferredValue, useMemo, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { LIBRARY_CLASS, LibraryNote, LibraryScroll, LibrarySearch } from "@/components/ui/Library"
import { useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX, TREE_ROW, TreeChevron, TreeLead, TreeMark, childPlacement, textStartPx, type Placement,
} from "@/components/ui/TreeGuides"
import { useHostAccess } from "@/contexts/SettingsContext"
import { FactoryDocs } from "@/features/factory/panel/FactoryDocs"
import { frontThread } from "@/features/pi/frontThread"
import { useLoaded } from "@/hooks/useLoaded"
import { useStore } from "@/hooks/useStore"
import { readRepoMapSearchIndex } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { ancestorIds, ROOT_ID } from "@/lib/repo-map/nodes"
import { prepareSearch, rankEntries, type PreparedEntry } from "@/lib/repo-map/palette-lib"
import { buildTree, type TreeEntry } from "@/lib/repo-map/sidebar-lib"
import { cn, errorMessage, toggled } from "@/lib/utils"
import { RepoDocsList, useRepoDocsFolder } from "./RepoDocs"
import { useRepoGraph } from "./repoGraphs"
import { StateDot } from "./RepoNodePage"
import { openAgentPart, openDoc, openGraph, openNode, repoViews, showRepoView, useShownNode, useStagedEntry, type RepoView } from "./snapRepoMapView"

const SEARCH_RESULT_LIMIT = 50

interface TreeProps {
  openIds: ReadonlySet<string>
  selectedId: string | null
  onToggle: (id: string) => void
  onOpen: (id: string) => void
}

/** A click opens the page; on a directory it also unfolds it, and folds it when its page shows already. */
function TreeRows({ entry, placement, ...tree }: { entry: TreeEntry; placement: Placement } & TreeProps) {
  const { node, name, children } = entry
  const { openIds, selectedId, onToggle, onOpen } = tree
  const isDirectory = node.kind === "directory"
  const isOpen = openIds.has(node.id)
  const isSelected = selectedId === node.id
  const pick = () => {
    if (isDirectory && (isSelected || !isOpen)) onToggle(node.id)
    if (!isSelected) onOpen(node.id)
  }
  return (
    <>
      <button type="button" data-row="" aria-expanded={isDirectory ? isOpen : undefined} aria-current={isSelected || undefined} onClick={pick}
        className={cn(TREE_ROW, "flex items-center gap-1.5 pr-2")} style={{ height: TREE_LINE_HEIGHT_PX }}>
        <TreeLead placement={placement} hasChildrenShown={isOpen && children.length > 0}
          mark={isDirectory && <TreeMark depth={placement.depth}><TreeChevron isOpen={isOpen} /></TreeMark>} />
        <span className={cn(TREE_LABEL_TEXT, "min-w-0", isSelected ? "text-ink" : "text-ink-muted")} style={{ paddingLeft: textStartPx(placement.depth + 1) }}>{name}</span>
        <StateDot state={node.state} />
      </button>
      {isOpen && children.map((child, index) => (
        <TreeRows key={child.node.id} entry={child} placement={childPlacement(placement, index === children.length - 1)} {...tree} />
      ))}
    </>
  )
}

/** `entries` is undefined while they load. */
function SearchResults({ entries, error, query, onOpen }: { entries: PreparedEntry[] | undefined; error: unknown; query: string; onOpen: (id: string) => void }) {
  const results = useMemo(() => entries && rankEntries(entries, query, SEARCH_RESULT_LIMIT), [entries, query])
  if (error !== null) return <ErrorText className="px-2">The map could not be searched: {errorMessage(error, "unknown error")}</ErrorText>
  if (!results) return <LibraryNote>Searching…</LibraryNote>
  if (results.length === 0) return <LibraryNote>Nothing matches.</LibraryNote>
  return (
    <ul aria-label="Results">
      {results.map(({ id, nameStart, detail }) => (
        <li key={id}>
          <button type="button" data-row="" aria-label={id} onClick={() => onOpen(id)} className="w-full rounded px-2 py-1 text-left text-xs text-ink-muted hover:bg-hover hover:text-ink">
            <span className="block truncate">{id.slice(nameStart)}<span className="pl-2 text-ink-faint">{id.slice(0, nameStart)}</span></span>
            {detail && <span className="block truncate text-ink-faint">{detail.text}</span>}
          </button>
        </li>
      ))}
    </ul>
  )
}

function MapList({ repo, isShown }: { repo: string; isShown: boolean }) {
  const repository = baseName(repo)
  const { graph, error } = useRepoGraph(repository, isShown)
  const root = useMemo(() => graph && buildTree(graph), [graph])
  const selectedId = useShownNode(repo)
  const [toggledIds, setToggledIds] = useState<ReadonlySet<string>>(() => new Set([ROOT_ID]))
  const [revealedId, setRevealedId] = useState<string | null>(null)
  const [query, setQuery] = useState("")
  const shownQuery = useDeferredValue(query.trim())
  // Read with the first search and kept for the next ones: it holds the text of every page
  const [hasSearched, setHasSearched] = useState(false)
  if (shownQuery !== "" && !hasSearched) setHasSearched(true)
  const { value: searchIndex, error: searchError } = useLoaded(hasSearched ? repository : null, readRepoMapSearchIndex)
  const searchEntries = useMemo(() => searchIndex && prepareSearch(searchIndex.entries), [searchIndex])
  // What the graph or a page selected shows in the tree
  if (selectedId !== revealedId) {
    setRevealedId(selectedId)
    if (selectedId !== null) setToggledIds(new Set([...toggledIds, ...ancestorIds(selectedId)]))
  }
  const open = (id: string) => {
    openGraph(repo)
    openNode(repo, id)
  }
  return <>
    <LibrarySearch label="Search the map" query={query} onQuery={setQuery} />
    <LibraryScroll>
      {shownQuery !== "" && <SearchResults entries={searchEntries} error={searchError} query={shownQuery} onOpen={open} />}
      {shownQuery === "" && root && <div role="group" aria-label="Files">
        <TreeRows entry={root} placement={ROOT_PLACEMENT} openIds={toggledIds} selectedId={selectedId} onToggle={(id) => setToggledIds((ids) => toggled(ids, id))} onOpen={open} />
      </div>}
      {shownQuery === "" && !root && (error === null ? <LibraryNote>Loading the map…</LibraryNote> : <ErrorText className="px-2">The map could not be read: {error}</ErrorText>)}
    </LibraryScroll>
  </>
}

function AgentsList({ repo }: { repo: string }) {
  const shown = useStagedEntry("agents")
  return <LibraryScroll><FactoryDocs repo={repo} shownPart={shown?.[2] ?? null} onOpenPart={(role, name) => openAgentPart(repo, role, name)} /></LibraryScroll>
}

/** `projectRepo`: checkout it was opened for, null to follow the session in front. */
export function RepoMapSidebar({ id, view, projectRepo }: { id: string; view: RepoView | ""; projectRepo: string | null }) {
  const threadRepo = useStore(frontThread, (thread) => thread?.repo ?? null)
  const repo = projectRepo ?? threadRepo
  if (repo === null) return <LibraryNote>No session is open.</LibraryNote>
  return <RepoLists key={repo} id={id} view={view} repo={repo} />
}

function RepoLists({ id, view: storedView, repo }: { id: string; view: RepoView | ""; repo: string }) {
  const isShown = useIsToolShown(id)
  const docsFolder = useRepoDocsFolder(repo)?.path ?? null
  const shownPage = useStagedEntry("docs")?.[1] ?? null
  const isAgentPartShown = useStagedEntry("agents") !== null
  // A reload restores the mode without its view: the list then follows what the middle shows
  const view: RepoView = storedView || (shownPage !== null ? "docs" : isAgentPartShown ? "agents" : "map")
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 pl-4 pr-2.5">
        <span className="truncate text-xs font-medium text-ink">{baseName(repo)}</span>
        <ViewSwitch label="Show the repository's" value={view} options={repoViews(useHostAccess(), docsFolder !== null)}
          onChange={(next) => showRepoView(id, repo, next, docsFolder)} {...ROW_SWITCH_CLASSES} />
      </div>
      {view === "map" && <MapList repo={repo} isShown={isShown} />}
      {view === "docs" && docsFolder !== null && <RepoDocsList docsFolder={docsFolder} page={shownPage} onOpen={(page) => openDoc(docsFolder, page)} />}
      {view === "agents" && <AgentsList repo={repo} />}
    </div>
  )
}

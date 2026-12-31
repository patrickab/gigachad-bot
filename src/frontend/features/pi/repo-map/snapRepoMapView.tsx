// The repo map as a mode of the left sidebar: its lists there, the graph or a text in the middle, what the map tells of a file or
// directory in the side panel. The repo name in a session's composer opens it.
"use client"

import dynamic from "next/dynamic"
import { FolderTree } from "lucide-react"
import type { MapViewRole } from "agent-factory/answers"
import { frontTab, showContent, showStage, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { closeView, navigateView, openViews, type OpenView } from "@/components/ui/snap-view/openViews"
import { toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "@/features/pi/frontThread"
import { useStore } from "@/hooks/useStore"
import { baseName } from "@/lib/paths"

const LazySidebar = dynamic(() => import("./RepoMapSidebar").then((m) => ({ default: m.RepoMapSidebar })), { ssr: false })
const LazyGraph = dynamic(() => import("./RepoGraph").then((m) => ({ default: m.RepoGraph })), { ssr: false })
const LazyNodePage = dynamic(() => import("./RepoNodePage").then((m) => ({ default: m.RepoNodePage })), { ssr: false })
const LazyDocPage = dynamic(() => import("./RepoDocs").then((m) => ({ default: m.RepoDocPage })), { ssr: false })
const LazyAgentPart = dynamic(() => import("@/features/factory/panel/FactoryDocs").then((m) => ({ default: m.FactoryDocPart })), { ssr: false })

export type RepoView = "map" | "docs" | "agents"

const MAP_VIEW = ["map", "Map"] as const
const DOCS_VIEW = ["docs", "Docs"] as const
const AGENTS_VIEW = ["agents", "Agents"] as const

/** The map and what agents read of it need host access, the docs a `.docs` folder. */
export function repoViews(hasHostAccess: boolean, hasDocs: boolean): readonly (readonly [RepoView, string])[] {
  return [...(hasHostAccess ? [MAP_VIEW] : []), ...(hasDocs ? [DOCS_VIEW] : []), ...(hasHostAccess ? [AGENTS_VIEW] : [])]
}

/** A view's `path`: the checkout and what of it is shown. */
const entryPath = (repo: string, ...entry: string[]) => JSON.stringify([repo, ...entry])
const entryOf = (path: string) => JSON.parse(path) as string[]

const nodeView = defineSnapView({
  kind: "repo-map-node",
  noun: "page",
  icon: FolderTree,
  useTitle: ({ path }) => { const [repo, id] = entryOf(path); return id === "/" ? baseName(repo) : baseName(id.replace(/\/$/, "")) },
  render: ({ id, path }) => <NodePage viewId={id} path={path} />,
  showsFile: false,
})

const graphView = defineSnapView({
  kind: "repo-map-graph",
  noun: "map",
  icon: FolderTree,
  useTitle: ({ path }) => baseName(entryOf(path)[0]),
  render: ({ id, path }) => <Graph viewId={id} repo={entryOf(path)[0]} />,
  isBarless: true,
  showsFile: false,
})

const docView = defineSnapView({
  kind: "repo-map-doc",
  noun: "page",
  icon: FolderTree,
  useTitle: ({ path }) => { const [folder, page] = entryOf(path); return page === "" ? baseName(folder) : baseName(page) },
  render: ({ path }) => { const [folder, page] = entryOf(path); return <LazyDocPage docsFolder={folder} page={page} onOpen={(next) => openDoc(folder, next)} /> },
  showsFile: false,
})

const agentPartView = defineSnapView({
  kind: "repo-map-agent-part",
  noun: "part",
  icon: FolderTree,
  useTitle: ({ path }) => entryOf(path)[2] || "What agents read",
  render: ({ path }) => { const [repo, role, name] = entryOf(path); return <LazyAgentPart repo={repo} role={role as MapViewRole} name={name} /> },
  showsFile: false,
})

function NodePage({ viewId, path }: { viewId: string; path: string }) {
  const [repo, id] = entryOf(path)
  return <LazyNodePage repository={baseName(repo)} nodeId={id} isShown={useIsContentShown(viewId)} onOpen={(next) => openNode(repo, next)}
    onOpenFile={(file) => frontThread.get()?.openFile(`${repo}/${file}`)} />
}

function Graph({ viewId, repo }: { viewId: string; repo: string }) {
  return <LazyGraph repository={baseName(repo)} selectedId={useShownNode(repo)} isShown={useIsContentShown(viewId)} onSelect={(id) => id === null ? closeNode() : openNode(repo, id)} />
}

export const openGraph = (repo: string) => showStage(graphView, { path: entryPath(repo) })
export const openNode = (repo: string, id: string) => showContent(nodeView, { path: entryPath(repo, id) })
export const openDoc = (docsFolder: string, page: string) => showStage(docView, { path: entryPath(docsFolder, page) })
export const openAgentPart = (repo: string, role: MapViewRole, name: string) => showStage(agentPartView, { path: entryPath(repo, role, name) })

/** Closes the page opened beside the tab in front. One taken out as a window and those of other tabs stay. */
function closeNode() {
  const tabId = frontTab.get()
  const isPageBeside = (view: OpenView) => view.kind === nodeView.kind && view.dockedIn === tabId && (view.mode === repoMapView.kind || view.isPreview === true)
  if (tabId === null) return
  for (const view of openViews.get().filter(isPageBeside)) closeView(view.id)
}

/** What of the docs or the agents' parts fills the middle: `[folder, page]` or `[repo, role, name]`. */
export function useStagedEntry(view: "docs" | "agents"): string[] | null {
  const kind = view === "docs" ? docView.kind : agentPartView.kind
  const tabId = useStore(frontTab)
  const path = useStore(openViews, (views) => views.find((open) => open.kind === kind && open.isStage && open.dockedIn === tabId)?.path ?? null)
  return path === null ? null : entryOf(path)
}

/** The node of `repo`'s map shown beside the tab in front. */
export function useShownNode(repo: string): string | null {
  const path = useShownContent(nodeView)
  if (path === null) return null
  const [shownRepo, id] = entryOf(path)
  return shownRepo === repo ? id : null
}

export const repoMapView = defineSnapView({
  kind: "repo-map",
  noun: "repo map",
  icon: FolderTree,
  useTitle: () => "Repo map",
  render: ({ id, path, repo = null }) => <LazySidebar id={id} view={path as RepoView | ""} projectRepo={repo} />,
  showsFile: false,
  sidebarTool: { order: 5, scope: "composer", windowSize: { width: 420, height: 680 } },
})

/** Fills the middle with what `view` starts with. */
function openStart(repo: string, view: RepoView, docsFolder: string | null) {
  if (view === "map") openGraph(repo)
  else if (view === "agents") openAgentPart(repo, "orchestrator", "")
  else if (docsFolder !== null) openDoc(docsFolder, "")
}

/** Shows another list in the sidebar, whose view is `id`, and its start in the middle. */
export function showRepoView(id: string, repo: string, view: RepoView, docsFolder: string | null) {
  navigateView(id, { path: view })
  closeNode()
  openStart(repo, view, docsFolder)
}

/** Opens the checkout `repo` at `firstView`, or closes it when it is open. */
export function toggleRepoMap(repo: string, firstView: RepoView, docsFolder: string | null) {
  toggleMode(repoMapView, { repo, isOfRepo: true })
  const tool = openViews.get().find((view) => view.kind === repoMapView.kind)
  if (tool) showRepoView(tool.id, repo, firstView, docsFolder)
}

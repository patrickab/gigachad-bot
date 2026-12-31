// The page beside the factory's sidebar: the graph of the plans it lists and the factory's analytics.
"use client"

import { useState, type ReactNode } from "react"
import dynamic from "next/dynamic"
import { LIBRARY_CLASS, LibraryNote, LibraryPageHead } from "@/components/ui/Library"
import { showContent } from "@/components/ui/snap-view/content"
import { openViews, PUT_AWAY, type OpenView } from "@/components/ui/snap-view/openViews"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { FactoryGraphPage } from "@/features/factory/panel/FactoryGraphPage"
import { useStore } from "@/hooks/useStore"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { cn } from "@/lib/utils"
import { frontThread } from "../frontThread"
import { useProjectThread } from "../projectThread"
import { useThreadWork } from "../useThreadWork"
import { itemPath } from "./factoryPaths"
import { factoryItemView, factoryView } from "./snapFactoryView"

const LazyThreadAnalytics = dynamic(() => import("./ThreadAnalytics").then((m) => ({ default: m.ThreadAnalytics })), { ssr: false })

const VIEWS = [["graph", "Graph"], ["analytics", "Analytics"]] as const
type View = (typeof VIEWS)[number][0]

const isOpenFactory = ({ kind, dockedIn }: OpenView) => kind === factoryView.kind && dockedIn !== PUT_AWAY

interface PageProps {
  isShown: boolean
  viewSwitch: ReactNode
}

function Graph({ brainstormRef, threadId, origin, ownIds, ...page }: PageProps & { brainstormRef: BrainstormRef; threadId: string | null; origin: string | null; ownIds: readonly string[] }) {
  return <FactoryGraphPage brainstormRef={brainstormRef} origin={origin} ownIds={ownIds} {...page}
    onOpenItem={(target, title) => void showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, target), title })} />
}

function GraphOfThread({ threadId, repo, ...page }: PageProps & { threadId: string; repo: string }) {
  const { origin, otherOwnIds, brainstorm } = useThreadWork(threadId)
  return <Graph brainstormRef={brainstorm ?? { repo, store: repo }} threadId={threadId} origin={origin} ownIds={[origin, ...otherOwnIds]} {...page} />
}

/** The plans the factory's sidebar lists. */
function GraphOfProject(page: PageProps) {
  const projectRepo = useStore(openViews, (views) => views.find(isOpenFactory)?.repo ?? null)
  const thread = useProjectThread(projectRepo)
  if (thread === null) return <><LibraryPageHead actions={page.viewSwitch} /><LibraryNote>Open a project or an agent chat to see its plans.</LibraryNote></>
  const { threadId, repo } = thread
  if (threadId === null) return <Graph key={repo} brainstormRef={{ repo, store: repo }} threadId={null} origin={null} ownIds={[]} {...page} />
  return <GraphOfThread key={threadId} threadId={threadId} repo={repo} {...page} />
}

export function FactoryPage({ isShown }: { isShown: boolean }) {
  const threadId = useStore(frontThread, (thread) => thread?.threadId ?? null)
  const [view, setView] = useState<View>("graph")
  const viewSwitch = <ViewSwitch<View> label="Show the factory's" value={view} onChange={setView} options={VIEWS} {...ROW_SWITCH_CLASSES} />
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      {view === "graph" && <div className="min-h-0 flex-1"><GraphOfProject isShown={isShown} viewSwitch={viewSwitch} /></div>}
      {view === "analytics" && <>
        <LibraryPageHead place="All sessions" actions={viewSwitch} />
        <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-4 scrollbar-thin"><LazyThreadAnalytics key={threadId} threadId={threadId} /></div>
      </>}
    </div>
  )
}

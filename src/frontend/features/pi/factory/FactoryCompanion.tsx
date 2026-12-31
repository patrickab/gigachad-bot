// The page beside the factory's sidebar: the work of the session in front, the graph of the repository's plans and the factory's analytics.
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

const LazySessionLog = dynamic(() => import("../session-page/SessionLog").then((m) => ({ default: m.SessionLog })), { ssr: false })
const LazyThreadAnalytics = dynamic(() => import("./ThreadAnalytics").then((m) => ({ default: m.ThreadAnalytics })), { ssr: false })

const REPOSITORY_VIEWS = [["graph", "Graph"], ["analytics", "Analytics"]] as const
const VIEWS = [["work", "Work"], ...REPOSITORY_VIEWS] as const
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

/** Beside a chat outside the factory it is the session's work alone. */
export function FactoryCompanion({ isShown }: { isShown: boolean }) {
  const threadId = useStore(frontThread, (thread) => thread?.threadId ?? null)
  const isFactoryOpen = useStore(openViews, (views) => views.some(isOpenFactory))
  if (isFactoryOpen) return <FactoryViews threadId={threadId} isShown={isShown} />
  if (threadId === null) return <div className={LIBRARY_CLASS}><LibraryNote>No session is open.</LibraryNote></div>
  return <LazySessionLog key={threadId} threadId={threadId} isShown={isShown} />
}

function FactoryViews({ threadId, isShown }: { threadId: string | null; isShown: boolean }) {
  const [picked, setPicked] = useState<View>("work")
  // A chat not started yet has done nothing
  const view = threadId === null && picked === "work" ? "graph" : picked
  const viewSwitch = <ViewSwitch<View> label="Show the factory's" value={view} onChange={setPicked} options={threadId === null ? REPOSITORY_VIEWS : VIEWS} {...ROW_SWITCH_CLASSES} />
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      {threadId !== null && (
        // Stays mounted, so that it does not load anew on the way back
        <div className={view === "work" ? "min-h-0 flex-1" : "hidden"}>
          <LazySessionLog key={threadId} threadId={threadId} isShown={isShown && view === "work"} viewSwitch={viewSwitch} />
        </div>
      )}
      {view === "graph" && <div className="min-h-0 flex-1"><GraphOfProject isShown={isShown} viewSwitch={viewSwitch} /></div>}
      {view === "analytics" && <>
        <LibraryPageHead place="All sessions" actions={viewSwitch} />
        <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-4 scrollbar-thin"><LazyThreadAnalytics key={threadId} threadId={threadId} /></div>
      </>}
    </div>
  )
}

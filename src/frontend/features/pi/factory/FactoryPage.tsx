// The page beside the factory's tree: the graph of the plans it lists.
"use client"

import { useMemo } from "react"
import { LIBRARY_CLASS, LibraryNote } from "@/components/ui/Library"
import { openViews, PUT_AWAY, type OpenView } from "@/components/ui/snap-view/openViews"
import { FactoryGraphPage } from "@/features/factory/panel/FactoryGraphPage"
import type { FactoryViewOf } from "@/features/factory/panel/usePlanPages"
import { useStore } from "@/hooks/useStore"
import { cn } from "@/lib/utils"
import { useProjectThread } from "../projectThread"
import { useThreadWork } from "@/features/threads/useThreadWork"
import { openItem, useOpenItemId } from "./openItem"
import { factoryView } from "./snapFactoryView"

const isOpenFactory = ({ kind, dockedIn }: OpenView) => kind === factoryView.kind && dockedIn !== PUT_AWAY

interface GraphProps {
  repo: string
  viewOf: FactoryViewOf
  openItemId: string | null
  isShown: boolean
}

function GraphOfRepository({ repo, ...props }: GraphProps) {
  const brainstormRef = { repo, store: repo }
  return <FactoryGraphPage brainstormRef={brainstormRef} origin={null} ownIds={null} {...props}
    onOpenItem={(itemId, title) => openItem({ brainstormRef, threadId: null, itemId }, title)} />
}

function GraphOfThread({ threadId, repo, ...props }: GraphProps & { threadId: string }) {
  const { origin, otherOwnIds, brainstorm, isFactorySession } = useThreadWork(threadId)
  const ownIds = useMemo(() => isFactorySession ? new Set([origin, ...otherOwnIds]) : null, [isFactorySession, origin, otherOwnIds])
  const brainstormRef = brainstorm ?? { repo, store: repo }
  // Without ids of its own the graph would draw the plans of every session
  if (props.viewOf === "session" && ownIds === null) return <LibraryNote>{isFactorySession === null ? "Loading the plans of this session…" : "This session has no plans or waves."}</LibraryNote>
  return <FactoryGraphPage brainstormRef={brainstormRef} origin={origin} ownIds={ownIds} {...props}
    onOpenItem={(itemId, title) => openItem({ brainstormRef, threadId, itemId }, title)} />
}

export function FactoryPage({ isShown }: { isShown: boolean }) {
  const projectRepo = useStore(openViews, (views) => views.find(isOpenFactory)?.repo ?? null)
  const thread = useProjectThread(projectRepo)
  const openItemId = useOpenItemId()
  if (thread === null) return <LibraryNote>Open a project or an agent chat to see its plans.</LibraryNote>
  const { threadId, repo } = thread
  const props: GraphProps = { repo, viewOf: projectRepo === null ? "session" : "project", openItemId, isShown }
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <div className="min-h-0 flex-1">
        {threadId === null ? <GraphOfRepository key={repo} {...props} /> : <GraphOfThread key={threadId} threadId={threadId} {...props} />}
      </div>
    </div>
  )
}

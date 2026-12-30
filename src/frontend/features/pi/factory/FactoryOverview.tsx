// The factory overview for the thread in front: its repository's plans, narrowed to what a planning thread owns.
// Only "Plan in this chat" makes a thread a planning session, never a look at the overview.
"use client"

import { useLayoutEffect } from "react"
import { BookOpen, ChartNoAxesColumn, History, Workflow } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryNote } from "@/components/ui/Library"
import { ErrorText } from "@/components/ui/ErrorText"
import { showContent, showStage, useFrontContent } from "@/components/ui/snap-view/content"
import { showCompanion } from "@/components/ui/snap-view/sidebarTools"
import { FactorySidebar } from "@/features/factory/panel/FactorySidebar"
import { AGENT_VIEW } from "@/features/factory/panel/agentWindow"
import { OVERVIEW_TAB } from "@/features/factory/panel/brainstormDocument"
import { SlimTreeContext } from "@/features/factory/panel/PlanTree"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory } from "@/lib/client"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { useProjectThread } from "../projectThread"
import { useThreadWork } from "../useThreadWork"
import { ALL_PLANS, itemPath, parseItemPath, shownItemId } from "./factoryPaths"
import { factoryAnalyticsView, factoryDocsView, factoryItemView, factoryView } from "./snapFactoryView"

interface OverviewProps {
  isShown: boolean
  revealDecisionId: string | null
  onRevealed: () => void
}

const PAGE_KINDS = [factoryItemView.kind, AGENT_VIEW.kind]

function useOpenItemId(): string | null {
  const page = useFrontContent(PAGE_KINDS)
  if (page === null) return null
  return page.kind === AGENT_VIEW.kind ? page.path.slice(page.path.indexOf(":") + 1) : shownItemId(parseItemPath(page.path))
}

function Pages({ threadId, brainstormRef }: { threadId: string | null; brainstormRef: BrainstormRef }) {
  const { repo } = brainstormRef
  return <>
    {threadId !== null && <IconButton icon={History} label="Work of this session" className={LIBRARY_ICON_CLASS} onClick={() => showCompanion(factoryView)} />}
    <IconButton icon={Workflow} label="Graph of all plans" className={LIBRARY_ICON_CLASS}
      onClick={() => showStage(factoryItemView, { path: itemPath({ brainstormRef, threadId }, { documentId: ALL_PLANS, tab: OVERVIEW_TAB }), title: "All plans" })} />
    <IconButton icon={ChartNoAxesColumn} label="Analytics" className={LIBRARY_ICON_CLASS} onClick={() => showContent(factoryAnalyticsView, { path: threadId ?? "" })} />
    <IconButton icon={BookOpen} label="Agent docs" className={LIBRARY_ICON_CLASS} onClick={() => showContent(factoryDocsView, { path: repo })} />
  </>
}

function OfThread({ threadId, repo, isShown, ...reveal }: OverviewProps & { threadId: string; repo: string }) {
  const { origin, otherOwnIds, brainstorm, isRead, error, refresh } = useThreadWork(threadId)
  const selectedId = useOpenItemId()
  const plan = useAsyncAction(async () => {
    await callFactory("brainstorm.open", { repo }, { origin })
    refresh()
  }, "Planning could not start")
  const brainstormRef = brainstorm ?? { repo, store: repo }
  return (
    <FactorySidebar brainstormRef={brainstormRef} hasBrainstorm={brainstorm !== null} origin={origin} otherOwnIds={otherOwnIds} isShown={isShown} error={error}
      {...reveal} selectedId={selectedId} pages={<Pages threadId={threadId} brainstormRef={brainstormRef} />}
      onOpenItem={(target, title) => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, target), title })}
      // Before every id was read, opening would point an existing brainstorm at the thread's folder
      planHere={brainstorm === null && isRead && <div className="px-2 text-xs">
        <button type="button" disabled={plan.pending} onClick={() => void plan.run()} className="rounded-lg bg-surface-elevated px-3 py-1.5 text-ink hover:bg-hover disabled:opacity-40">Plan in this chat</button>
        <ErrorText className="pt-1">{plan.error}</ErrorText>
      </div>} />
  )
}

function OfRepository({ repo, isShown, ...reveal }: OverviewProps & { repo: string }) {
  const brainstormRef = { repo, store: repo }
  const selectedId = useOpenItemId()
  return (
    <FactorySidebar brainstormRef={brainstormRef} hasBrainstorm={false} origin={null} isShown={isShown} {...reveal} selectedId={selectedId} pages={<Pages threadId={null} brainstormRef={brainstormRef} />}
      onOpenItem={(target, title) => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId: null }, target), title })} />
  )
}

/** `isSlim`: it lies in the sidebar, where the trees show no figures. */
export function FactoryOverview({ isSlim = false, ...props }: OverviewProps & { isSlim?: boolean }) {
  const thread = useProjectThread("factory")
  const showsPlans = props.isShown && thread !== null
  // A layout effect: the plans end the interaction in an effect of the same commit when their answer is cached
  useLayoutEffect(() => {
    if (!showsPlans) return
    startInteraction("open_plans")
    return () => cancelInteraction("open_plans")
  }, [showsPlans])
  if (thread === null) return <div className={LIBRARY_CLASS}><LibraryNote>Open a project or an agent chat to see its plans.</LibraryNote></div>
  return (
    <SlimTreeContext.Provider value={isSlim}>
      {thread.threadId === null
        ? <OfRepository key={thread.repo} repo={thread.repo} {...props} />
        : <OfThread key={thread.threadId} threadId={thread.threadId} repo={thread.repo} {...props} />}
    </SlimTreeContext.Provider>
  )
}

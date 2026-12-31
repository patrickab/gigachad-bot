// The factory overview: a project's plans, or for a session only its own first. A session that plans nothing gets none of others.
// Only "Plan in this chat" makes a thread a planning session, never a look at the overview.
"use client"

import { useLayoutEffect, type ReactNode } from "react"
import { LIBRARY_CLASS, LibraryNote } from "@/components/ui/Library"
import { ErrorText } from "@/components/ui/ErrorText"
import { Spinner } from "@/components/ui/Spinner"
import { showContent, useFrontContent } from "@/components/ui/snap-view/content"
import { FactorySidebar } from "@/features/factory/panel/FactorySidebar"
import { AGENT_VIEW } from "@/features/factory/panel/agentWindow"
import { SlimTreeContext } from "@/features/factory/panel/PlanTree"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { cn } from "@/lib/utils"
import { useProjectThread } from "../projectThread"
import { useThreadWork } from "../useThreadWork"
import { itemPath, parseItemPath, shownItemId } from "./factoryPaths"
import { factoryItemView } from "./snapFactoryView"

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

const NoPlansOfSession = ({ children }: { children?: ReactNode }) =>
  <div className={cn(LIBRARY_CLASS, "flex-col")}><LibraryNote>This session has no plans or waves. All plans are in the factory of its project.</LibraryNote>{children}</div>

/** `isOfProject`: opened for the project, whose plans show in full at first; else the session's own do. */
function OfThread({ threadId, repo, isOfProject, isShown, ...reveal }: OverviewProps & { threadId: string; repo: string; isOfProject: boolean }) {
  const { origin, otherOwnIds, brainstorm, isFactorySession, isRead, error, refresh } = useThreadWork(threadId)
  const selectedId = useOpenItemId()
  const plan = useAsyncAction(async () => {
    await callFactory("brainstorm.open", { repo }, { origin })
    refresh()
  }, "Planning could not start")
  const brainstormRef = brainstorm ?? { repo, store: repo }
  // Before every id was read, opening would point an existing brainstorm at the thread's folder
  const planHere = brainstorm === null && isRead && <div className="px-2 text-xs">
    <button type="button" disabled={plan.pending} onClick={() => void plan.run()} className="rounded-lg bg-surface-elevated px-3 py-1.5 text-ink hover:bg-hover disabled:opacity-40">Plan in this chat</button>
    <ErrorText className="pt-1">{plan.error}</ErrorText>
  </div>
  if (!isOfProject && isFactorySession === null) return <div className={LIBRARY_CLASS}>{error ? <ErrorText className="px-3 py-1">Factory not updated: {error}</ErrorText> : <Spinner label="Loading the plans of this session" />}</div>
  if (!isOfProject && !isFactorySession) return <NoPlansOfSession>{planHere}</NoPlansOfSession>
  return (
    <FactorySidebar brainstormRef={brainstormRef} isFactorySession={isFactorySession ?? false} firstScope={isOfProject ? "global" : "local"} origin={origin} otherOwnIds={otherOwnIds} isShown={isShown} error={error}
      {...reveal} selectedId={selectedId}
      onOpenItem={(target, title) => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, target), title })}
      planHere={planHere} />
  )
}

function OfRepository({ repo, isShown, ...reveal }: OverviewProps & { repo: string }) {
  const brainstormRef = { repo, store: repo }
  const selectedId = useOpenItemId()
  return (
    <FactorySidebar brainstormRef={brainstormRef} isFactorySession={false} origin={null} isShown={isShown} {...reveal} selectedId={selectedId}
      onOpenItem={(target, title) => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId: null }, target), title })} />
  )
}

/** `projectRepo`: checkout of the project it was opened for, null to follow the session in front. `isSlim`: it lies in the sidebar, where the trees show no figures. */
export function FactoryOverview({ projectRepo, isSlim = false, ...props }: OverviewProps & { projectRepo: string | null; isSlim?: boolean }) {
  const thread = useProjectThread(projectRepo)
  const isOfProject = projectRepo !== null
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
      {thread.threadId !== null
        ? <OfThread key={`${thread.threadId}:${isOfProject}`} threadId={thread.threadId} repo={thread.repo} isOfProject={isOfProject} {...props} />
        : isOfProject ? <OfRepository key={thread.repo} repo={thread.repo} {...props} /> : <NoPlansOfSession />}
    </SlimTreeContext.Provider>
  )
}

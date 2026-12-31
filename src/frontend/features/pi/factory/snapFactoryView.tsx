// Registers the factory's views: the overview in the left sidebar, and its entries, analytics and agent docs beside the tab.
"use client"

import dynamic from "next/dynamic"
import { BookOpen, ChartNoAxesColumn, Factory, Workflow } from "lucide-react"
import { frontTab, isContentInSight, useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { closePagesOverCompanion, enterMode, leaveMode, modeRepo, openSidebarTool, returnToDefaultView, stepOutOfMode, uncoverTab, useIsInSidebar, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import type { DocumentTab, DocumentView } from "@/features/factory/panel/brainstormDocument"
import { piSessionFolder, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { frontThread } from "../frontThread"
import { leaveOverview, shownOverviews } from "../session-page/shownOverviews"
import { sessionWorkView, showSessionWork } from "../session-page/snapSessionLog"
import { itemKey, itemPath, parseItemPath, type FactoryItem } from "./factoryPaths"

const LazyFactoryOverview = dynamic(() => import("./FactoryOverview").then((m) => ({ default: m.FactoryOverview })), { ssr: false })
const LazyThreadItemPage = dynamic(() => import("./ThreadItemPage").then((m) => ({ default: m.ThreadItemPage })), { ssr: false })
const LazyThreadAnalytics = dynamic(() => import("./ThreadAnalytics").then((m) => ({ default: m.ThreadAnalytics })), { ssr: false })
const LazyFactoryDocs = dynamic(() => import("@/features/factory/panel/FactoryDocs").then((m) => ({ default: m.FactoryDocs })), { ssr: false })

/** Whether `item` was opened from the session in front, whoever owns it; one whose factory work is not known yet counts. */
function isOfSessionInFront({ threadId }: FactoryItem): boolean {
  const front = frontThread.get()
  return front !== null && front.threadId === threadId && front.isFactorySession !== false
}

function ItemContent({ id, path }: { id: string; path: string }) {
  const item = parseItemPath(path)
  const repositories = usePiRepositories()
  const showDecision = (decisionId: string) => {
    const project = piSessionFolder({ cwd: item.brainstormRef.repo }, repositories)
    openSidebarTool(factoryView, decisionId, isOfSessionInFront(item) ? null : project)
  }
  // The tab is part of the path, so the overview's tree and the page agree on it; another tab keeps the page and what is typed in it
  const show = (tab: DocumentTab, view?: DocumentView) => navigateView(id, { path: itemPath(item, { documentId: item.itemId, tab, view }) })
  return <LazyThreadItemPage key={itemKey(item)} item={item} isShown={useIsContentShown(id)} onSelectTab={(tab) => show(tab)} onSelectView={(view) => show(item.tab, view)}
    onShowDecision={showDecision} />
}

/** `path` is `itemPath`. */
export const factoryItemView = defineSnapView({
  kind: "factory-item",
  noun: "plan",
  icon: Workflow,
  useTitle: ({ title }) => title || "Plan",
  render: ({ id, path }) => <ItemContent id={id} path={path} />,
  showsFile: false,
})

/** `path` is the thread whose waves can be picked, "" for none. */
export const factoryAnalyticsView = defineSnapView({
  kind: "factory-analytics",
  noun: "factory analytics",
  icon: ChartNoAxesColumn,
  useTitle: () => "Analytics",
  render: ({ path }) => <div className="h-full overflow-y-auto bg-surface px-3 py-2 scrollbar-thin"><LazyThreadAnalytics key={path} threadId={path || null} /></div>,
  showsFile: false,
})

/** What an agent loads of the map of the repository at `path`. */
export const factoryDocsView = defineSnapView({
  kind: "factory-docs",
  noun: "agent docs",
  icon: BookOpen,
  useTitle: () => "Agent docs",
  render: ({ path }) => <div className="h-full overflow-y-auto bg-surface px-3 py-2 scrollbar-thin"><LazyFactoryDocs key={path} repo={path} /></div>,
  showsFile: false,
})

function Overview({ id, ...props }: { id: string; projectRepo: string | null; revealDecisionId: string | null; onRevealed: () => void }) {
  return <LazyFactoryOverview isShown={useIsToolShown(id)} isSlim={useIsInSidebar(id)} {...props} />
}

/** The work of the session in front. None for a chat not started yet, nor on the overview, which stands without a side panel. */
function companionOfFront() {
  const front = frontThread.get()
  if (!front) return sessionWorkView
  const hasNoCompanion = front.threadId === null || shownOverviews.get()[front.threadId]
  return hasNoCompanion ? null : sessionWorkView
}

/** Whether the session of the tab in front is known to have started no waves or plans. */
function isSessionWithoutFactory(): boolean {
  const front = frontThread.get()
  return front !== null && front.tabId === frontTab.get() && front.isFactorySession === false
}

/** `path` is a decision to show, "" for none. */
export const factoryView = defineSnapView({
  kind: "factory",
  noun: "factory",
  icon: Factory,
  useTitle: () => "Factory",
  render: ({ id, path, repo = null }) => <Overview id={id} projectRepo={repo} revealDecisionId={path || null} onRevealed={() => navigateView(id, { path: "" })} />,
  showsFile: false,
  sidebarTool: {
    order: 3, scope: "project", altKey: "p", windowSize: { width: 1080, height: 760 }, keepsInbox: true,
    companion: companionOfFront,
    isOfferedToSession: () => !isSessionWithoutFactory(),
  },
})

/** Show the own plans of the session in front, whichever project the factory was open for, without the pages opened for another session. */
function showFactoryOfSession() {
  enterMode(factoryView, { path: "", repo: null, withCompanion: true })
  closePagesOverCompanion()
}

const isFactoryDocked = () => openViews.get().some(({ kind, dockedIn }) => kind === factoryView.kind && dockedIn === SIDEBAR_DOCK)

/** The session in front that the user entered with a press or Enter: its work stays beside the chat when the factory closes. */
let enteredThreadId: string | null = null

/** Only a factory session has a factory view: the one following the session in front closes once that is known to have no factory work. A project's own stays. */
function leaveFactoryWithoutWork() {
  if (!isSessionWithoutFactory() || !isFactoryDocked() || modeRepo(factoryView.kind) !== null) return
  const threadId = frontThread.get()?.threadId ?? null
  const isWorkKept = threadId !== null && threadId === enteredThreadId && !shownOverviews.get()[threadId]
  leaveMode()
  if (isWorkKept) showSessionWork()
}
frontThread.subscribe(() => {
  const threadId = frontThread.get()?.threadId ?? null
  if (threadId !== null && threadId !== enteredThreadId) enteredThreadId = null
  leaveFactoryWithoutWork()
})
frontTab.subscribe(leaveFactoryWithoutWork)

/** After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work. */
export function followPickedSession(threadId: string | null, isSupervisor: boolean) {
  enteredThreadId = null
  const front = frontThread.get()
  const isWithoutFactory = !isSupervisor && front?.threadId === threadId && front.isFactorySession === false
  if (!isWithoutFactory) showFactoryOfSession()
  else if (isFactoryDocked()) leaveMode()
}

/** From the overview of the session `threadId` in front to its chat with its work beside it, a factory session's with its factory view. */
export function enterFromOverview(threadId: string) {
  leaveOverview(threadId)
  enteredThreadId = threadId
  const isFactoryOpen = isFactoryDocked()
  if (frontThread.get()?.isFactorySession ?? isFactoryOpen) {
    showFactoryOfSession()
    return
  }
  uncoverTab()
  if (isFactoryOpen) leaveMode()
  showSessionWork()
}

/**
 * A press on the session `threadId` in front, which belongs to the checkout `project`: from its overview or its chat alone to
 * the chat with its work beside it, and from there back to the chat alone as Escape does.
 *
 * - A factory session's work comes with its factory view, also over that of another project
 * - Any other session leaves the factory view, which would show nothing of it
 * - While its factory work is not known yet, an open factory view stays until it is
 */
export function pressSessionInFront(threadId: string, project: string) {
  if (shownOverviews.get()[threadId]) return enterFromOverview(threadId)
  enteredThreadId = threadId
  const isFactoryOpen = isFactoryDocked()
  const repo = modeRepo(factoryView.kind)
  const isOfSession = repo === null || repo === project
  const isFactoryOfSessionOpen = isFactoryOpen && isOfSession
  if (frontThread.get()?.isFactorySession ?? isFactoryOpen) {
    if (isFactoryOfSessionOpen) {
      stepOutOfMode()
      return
    }
    showFactoryOfSession()
    return
  }
  const isWorkInSight = isContentInSight(sessionWorkView)
  uncoverTab()
  if (isFactoryOpen) leaveMode()
  if (!isWorkInSight) showSessionWork()
  else if (!isFactoryOpen) returnToDefaultView()
}

// Registers the factory's views: the overview in the left sidebar, and its entries, analytics and agent docs beside the tab.
"use client"

import dynamic from "next/dynamic"
import { BookOpen, ChartNoAxesColumn, Factory, Workflow } from "lucide-react"
import { isContentInSight, useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { closePagesOverCompanion, enterMode, leaveMode, modeRepo, openSidebarTool, returnToDefaultView, stepOutOfMode, uncoverTab, useIsInSidebar, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import { DEVICE_SETTINGS, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import type { DocumentTab, DocumentView } from "@/features/factory/panel/brainstormDocument"
import { frontThread } from "../frontThread"
import { leaveOverview, shownOverviews } from "../session-page/shownOverviews"
import { sessionWorkView, showSessionWork } from "../session-page/snapSessionLog"
import { itemKey, itemPath, parseItemPath } from "./factoryPaths"

const LazyFactoryOverview = dynamic(() => import("./FactoryOverview").then((m) => ({ default: m.FactoryOverview })), { ssr: false })
const LazyThreadItemPage = dynamic(() => import("./ThreadItemPage").then((m) => ({ default: m.ThreadItemPage })), { ssr: false })
const LazyThreadAnalytics = dynamic(() => import("./ThreadAnalytics").then((m) => ({ default: m.ThreadAnalytics })), { ssr: false })
const LazyFactoryDocs = dynamic(() => import("@/features/factory/panel/FactoryDocs").then((m) => ({ default: m.FactoryDocs })), { ssr: false })

function ItemContent({ id, path }: { id: string; path: string }) {
  const item = parseItemPath(path)
  // The tab is part of the path, so the overview's tree and the page agree on it; another tab keeps the page and what is typed in it
  const show = (tab: DocumentTab, view?: DocumentView) => navigateView(id, { path: itemPath(item, { documentId: item.itemId, tab, view }) })
  return <LazyThreadItemPage key={itemKey(item)} item={item} isShown={useIsContentShown(id)} onSelectTab={(tab) => show(tab)} onSelectView={(view) => show(item.tab, view)}
    onShowDecision={(decisionId) => openSidebarTool(factoryView, decisionId)} />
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

function Overview({ id, ...reveal }: { id: string; revealDecisionId: string | null; onRevealed: () => void }) {
  return <LazyFactoryOverview isShown={useIsToolShown(id)} isSlim={useIsInSidebar(id)} {...reveal} />
}

/** The work of the session in front. None for a chat not started yet, nor on the overview, which stands without a side panel. */
function companionOfFront() {
  const front = frontThread.get()
  if (!front) return sessionWorkView
  const hasNoCompanion = front.threadId === null || shownOverviews.get()[front.threadId]
  return hasNoCompanion ? null : sessionWorkView
}

/** `path` is a decision to show, "" for none. */
export const factoryView = defineSnapView({
  kind: "factory",
  noun: "factory",
  icon: Factory,
  useTitle: () => "Factory",
  render: ({ id, path }) => <Overview id={id} revealDecisionId={path || null} onRevealed={() => navigateView(id, { path: "" })} />,
  showsFile: false,
  sidebarTool: {
    order: 3, scope: "project", altKey: "p", windowSize: { width: 1080, height: 760 }, keepsInbox: true,
    companion: companionOfFront,
  },
})

/** Show the own plans of the session in front, whichever project the factory was open for, without the pages opened for another session. */
function showFactoryOfSession() {
  enterMode(factoryView, { path: "", repo: null, withCompanion: true })
  closePagesOverCompanion()
  writeDeviceSetting(DEVICE_SETTINGS.factoryPlanScope, "local")
}

const isFactoryDocked = () => openViews.get().some(({ kind, dockedIn }) => kind === factoryView.kind && dockedIn === SIDEBAR_DOCK)

let stopWaitingForWork = () => {}

/**
 * Leave the factory once the session `threadId` turns out to have no factory work, unless another one came to the front or the factory was left before.
 *
 * `isWorkKept` leaves the session's work beside its chat, which would close with the factory.
 */
function leaveFactoryIfWithoutWork(threadId: string | null, { isWorkKept }: { isWorkKept: boolean }) {
  stopWaitingForWork()
  const decide = () => {
    if (!isFactoryDocked()) return stopWaitingForWork()
    const front = frontThread.get()
    const isInFront = front?.threadId === threadId
    if (isInFront && front.isFactorySession === null) return
    stopWaitingForWork()
    if (!isInFront || front.isFactorySession !== false) return
    leaveMode()
    if (isWorkKept) showSessionWork()
  }
  const subscriptions = [frontThread.subscribe(decide), openViews.subscribe(decide)]
  stopWaitingForWork = () => subscriptions.forEach((unsubscribe) => unsubscribe())
  decide()
}

/** After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work. */
export function followPickedSession(threadId: string | null, isSupervisor: boolean) {
  const isFactorySession = isSupervisor || (frontThread.get()?.isFactorySession ?? true)
  if (isFactorySession) showFactoryOfSession()
  if (!isSupervisor) leaveFactoryIfWithoutWork(threadId, { isWorkKept: false })
}

/** From the overview of the session `threadId` in front to its chat with its work beside it, a factory session's with its factory view. */
export function enterFromOverview(threadId: string) {
  leaveOverview(threadId)
  const isFactoryOpen = isFactoryDocked()
  if (frontThread.get()?.isFactorySession ?? isFactoryOpen) {
    showFactoryOfSession()
    leaveFactoryIfWithoutWork(threadId, { isWorkKept: true })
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
    leaveFactoryIfWithoutWork(threadId, { isWorkKept: true })
    return
  }
  const isWorkInSight = isContentInSight(sessionWorkView)
  uncoverTab()
  if (isFactoryOpen) leaveMode()
  if (!isWorkInSight) showSessionWork()
  else if (!isFactoryOpen) returnToDefaultView()
}

// Registers the factory's views: the overview in the left sidebar, its entries beside the tab.
"use client"

import dynamic from "next/dynamic"
import { Factory, Workflow } from "lucide-react"
import { frontTab, useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { closePagesOverCompanion, enterMode, leaveMode, modeRepo, openSidebarTool, stepOutOfMode, uncoverTab, useIsInSidebar, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import type { DocumentTab, DocumentView } from "@/features/factory/panel/brainstormDocument"
import { piSessionFolder, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { frontThread } from "../frontThread"
import { factoryPageView } from "./snapFactoryPage"
import { itemKey, itemPath, parseItemPath, type FactoryItem } from "./factoryPaths"

const LazyFactoryOverview = dynamic(() => import("./FactoryOverview").then((m) => ({ default: m.FactoryOverview })), { ssr: false })
const LazyThreadItemPage = dynamic(() => import("./ThreadItemPage").then((m) => ({ default: m.ThreadItemPage })), { ssr: false })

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

function Overview({ id, ...props }: { id: string; projectRepo: string | null; revealDecisionId: string | null; onRevealed: () => void }) {
  return <LazyFactoryOverview isShown={useIsToolShown(id)} isSlim={useIsInSidebar(id)} {...props} />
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
    companion: () => factoryPageView,
    isOfferedToSession: () => !isSessionWithoutFactory(),
  },
})

/** Show the own plans of the session in front, whichever project the factory was open for, without the pages opened for another session. */
function showFactoryOfSession() {
  enterMode(factoryView, { path: "", repo: null, withCompanion: true })
  closePagesOverCompanion()
}

const isFactoryDocked = () => openViews.get().some(({ kind, dockedIn }) => kind === factoryView.kind && dockedIn === SIDEBAR_DOCK)

/** Only a factory session has a factory view: the one following the session in front closes once that is known to have no factory work. A project's own stays. */
function leaveFactoryWithoutWork() {
  if (!isSessionWithoutFactory() || !isFactoryDocked() || modeRepo(factoryView.kind) !== null) return
  leaveMode()
}
frontThread.subscribe(leaveFactoryWithoutWork)
frontTab.subscribe(leaveFactoryWithoutWork)

/** After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work. */
export function followPickedSession(threadId: string | null, isSupervisor: boolean) {
  const front = frontThread.get()
  const isWithoutFactory = !isSupervisor && front?.threadId === threadId && front.isFactorySession === false
  if (!isWithoutFactory) showFactoryOfSession()
  else if (isFactoryDocked()) leaveMode()
}

/**
 * A press on the session in front, which belongs to the checkout `project`.
 *
 * - A factory session's factory view opens, also over that of another project, or steps out as Escape does
 * - Any other session has no factory view: what covers its chat closes, and so does an open factory
 * - While its factory work is not known yet, an open factory view stays until it is
 */
export function pressSessionInFront(project: string) {
  const isFactoryOpen = isFactoryDocked()
  if (!(frontThread.get()?.isFactorySession ?? isFactoryOpen)) {
    uncoverTab()
    if (isFactoryOpen) leaveMode()
    return
  }
  const repo = modeRepo(factoryView.kind)
  const isOfSession = repo === null || repo === project
  if (isFactoryOpen && isOfSession) stepOutOfMode()
  else showFactoryOfSession()
}

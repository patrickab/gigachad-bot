// Registers the factory's views: the overview in the left sidebar, and its entries, analytics and agent docs beside the tab.
"use client"

import dynamic from "next/dynamic"
import { BookOpen, ChartNoAxesColumn, Factory, Workflow } from "lucide-react"
import { useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { closePagesOverCompanion, enterMode, modeRepo, openSidebarTool, stepOutOfMode, useIsInSidebar, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import type { DocumentTab, DocumentView } from "@/features/factory/panel/brainstormDocument"
import { frontThread } from "../frontThread"
import { leaveOverview } from "../session-page/shownOverviews"
import { sessionWorkView } from "../session-page/snapSessionLog"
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
    // A chat not started yet has done nothing
    companion: () => frontThread.get()?.threadId === null ? null : sessionWorkView,
  },
})

/** Show the factory of the session in front, whichever project it was open for, without the pages opened for another session. */
export function showFactoryOfSession() {
  enterMode(factoryView, { path: "", repo: null, withCompanion: true })
  closePagesOverCompanion()
}

/**
 * A press on the session `threadId` in front, which belongs to the checkout `project`: from its overview or its chat alone to
 * the chat with its factory, also over that of another project, and from there back to the chat alone as Escape does.
 */
export function pressSessionInFront(threadId: string, project: string) {
  const wasOnOverview = leaveOverview(threadId)
  const isFactoryOpen = openViews.get().some(({ kind, dockedIn }) => kind === factoryView.kind && dockedIn === SIDEBAR_DOCK)
  const repo = modeRepo(factoryView.kind)
  const isOfSession = repo === null || repo === project
  const isFactoryOfSessionOpen = isFactoryOpen && isOfSession
  if (wasOnOverview || !isFactoryOfSessionOpen) showFactoryOfSession()
  else stepOutOfMode()
}

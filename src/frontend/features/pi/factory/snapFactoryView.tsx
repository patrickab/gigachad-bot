// The factory of the front thread's repository as an overview in the left sidebar, and its plans, ideas, waves, analytics and agent docs as content beside the tab.
"use client"

import dynamic from "next/dynamic"
import { BookOpen, ChartNoAxesColumn, Factory, Workflow } from "lucide-react"
import { useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView } from "@/components/ui/snap-view/openViews"
import { openSidebarTool, useIsInSidebar, useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import type { DocumentTab, DocumentView } from "@/features/factory/panel/brainstormDocument"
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

/** A plan, idea, wave or task, whose `path` is `itemPath`. */
export const factoryItemView = defineSnapView({
  kind: "factory-item",
  noun: "plan",
  icon: Workflow,
  useTitle: ({ title }) => title || "Plan",
  render: ({ id, path }) => <ItemContent id={id} path={path} />,
  showsFile: false,
})

/** What the waves cost and where they waited; `path` is the thread whose waves can be picked, "" for none. */
export const factoryAnalyticsView = defineSnapView({
  kind: "factory-analytics",
  noun: "factory analytics",
  icon: ChartNoAxesColumn,
  useTitle: () => "Analytics",
  render: ({ path }) => <div className="h-full overflow-y-auto bg-surface px-3 py-2 scrollbar-thin"><LazyThreadAnalytics key={path} threadId={path || null} /></div>,
  showsFile: false,
})

/** What an agent loads of the map of the repository `path`. */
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
  sidebarTool: { order: 3, windowSize: { width: 1080, height: 760 } },
})

// Registers the pages beside the factory view: the graph of the repository's plans, and the factory's analytics.
"use client"

import dynamic from "next/dynamic"
import { ChartNoAxesColumn, Workflow } from "lucide-react"
import { useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"

const LazyAnalyticsPage = dynamic(() => import("./FactoryAnalyticsPage").then((m) => ({ default: m.FactoryAnalyticsPage })), { ssr: false })
const LazyFactoryPage = dynamic(() => import("./FactoryPage").then((m) => ({ default: m.FactoryPage })), { ssr: false })

function Page({ id }: { id: string }) {
  return <LazyFactoryPage isShown={useIsContentShown(id)} />
}

/** Follows the open factory view, so its `path` is "". */
export const factoryPageView = defineSnapView({
  kind: "factory-page",
  noun: "factory page",
  icon: Workflow,
  useTitle: () => "Plans",
  render: ({ id }) => <Page id={id} />,
  showsFile: false,
})

/** One page for all sessions, so its `path` is "". */
export const factoryAnalyticsView = defineSnapView({
  kind: "factory-analytics",
  noun: "factory analytics",
  icon: ChartNoAxesColumn,
  useTitle: () => "Analytics",
  render: () => <LazyAnalyticsPage />,
  showsFile: false,
})

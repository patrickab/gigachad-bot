// Registers the page beside the factory view: the graph of the repository's plans and the factory's analytics.
"use client"

import dynamic from "next/dynamic"
import { Workflow } from "lucide-react"
import { useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"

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

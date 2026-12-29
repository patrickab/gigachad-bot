// Makes the user's memory, which reads as topics with facts, a tool of the left sidebar that opens a topic beside the tab in front.
"use client"

import dynamic from "next/dynamic"
import { Brain } from "lucide-react"
import { showContent, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import { topicTitle } from "./memoryUtils"

const LazyMemoryLibrary = dynamic(() => import("./MemoryLibrary").then((m) => ({ default: m.MemoryLibrary })), { ssr: false })
const LazyMemoryTopic = dynamic(() => import("./MemoryLibrary").then((m) => ({ default: m.MemoryTopic })), { ssr: false })

function TopicPage({ id, path }: { id: string; path: string }) {
  return <LazyMemoryTopic key={path} topic={path} isShown={useIsContentShown(id)} />
}

const topicView = defineSnapView({
  kind: "memory-topic",
  noun: "topic",
  icon: Brain,
  useTitle: ({ path }) => topicTitle(path),
  render: ({ id, path }) => <TopicPage id={id} path={path} />,
  showsFile: false,
})

function Overview({ id }: { id: string }) {
  return <LazyMemoryLibrary isShown={useIsToolShown(id)} shownTopic={useShownContent(topicView)} onOpen={(topic) => showContent(topicView, { path: topic })} />
}

export const userMemoryView = defineSnapView({
  kind: "memory",
  noun: "memory",
  icon: Brain,
  useTitle: () => "Memory",
  render: ({ id }) => <Overview id={id} />,
  showsFile: false,
  sidebarTool: { order: 1, scope: "app", altKey: "m", windowSize: { width: 900, height: 680 } },
})

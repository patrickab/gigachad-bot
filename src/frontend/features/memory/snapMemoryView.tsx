// Makes a memory-store plugin, whose content reads as topics with facts, a tool of the left sidebar, and the user's memory one.
"use client"

import dynamic from "next/dynamic"
import { Brain, type LucideIcon } from "lucide-react"
import { showContent, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView, type SidebarTool, type SnapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import { editTopics, readTopic, topicTree } from "@/lib/client"
import type { EditResult, Topic, TopicEdit, TopicNode } from "@/lib/domain/memory"
import { topicTitle } from "./memoryUtils"

const LazyMemoryLibrary = dynamic(() => import("./MemoryLibrary").then((m) => ({ default: m.MemoryLibrary })), { ssr: false })
const LazyMemoryTopic = dynamic(() => import("./MemoryLibrary").then((m) => ({ default: m.MemoryTopic })), { ssr: false })

/** Must stay the same object: a new one reads everything again. */
export interface MemoryStoreSource {
  tree: () => Promise<TopicNode[]>
  read: (topic: string) => Promise<Topic>
  /** Results in the order of `edits`. Without it the library only shows. */
  edit?: (edits: TopicEdit[]) => Promise<EditResult[]>
}

export function defineMemoryStoreView({ kind, noun, title, icon, source, order }: {
  /** Stored with the open view: never rename it. */
  kind: string
  noun: string
  title: string
  icon: LucideIcon
  source: MemoryStoreSource
  order: SidebarTool["order"]
}): SnapViewKind {
  function TopicPage({ id, path }: { id: string; path: string }) {
    return <LazyMemoryTopic key={path} source={source} topic={path} isShown={useIsContentShown(id)} />
  }
  const topicView = defineSnapView({
    kind: `${kind}-topic`,
    noun: "topic",
    icon,
    useTitle: ({ path }) => topicTitle(path),
    render: ({ id, path }) => <TopicPage id={id} path={path} />,
    showsFile: false,
  })
  function Overview({ id }: { id: string }) {
    return <LazyMemoryLibrary source={source} isShown={useIsToolShown(id)} shownTopic={useShownContent(topicView)} onOpen={(topic) => showContent(topicView, { path: topic })} />
  }
  return defineSnapView({
    kind,
    noun,
    icon,
    useTitle: () => title,
    render: ({ id }) => <Overview id={id} />,
    showsFile: false,
    sidebarTool: { order, windowSize: { width: 900, height: 680 } },
  })
}

export const userMemoryView = defineMemoryStoreView({
  kind: "memory",
  noun: "memory",
  title: "Memory",
  icon: Brain,
  source: { tree: () => topicTree(), read: readTopic, edit: editTopics },
  order: 1,
})

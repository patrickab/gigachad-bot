// Registers a picked session's log and the factory's companion, both beside a chat.
"use client"

import dynamic from "next/dynamic"
import { History } from "lucide-react"
import { frontTab, showContent, useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { showOwnBeside } from "@/components/ui/snap-view/openViews"
import type { SessionRow } from "@/lib/client"

const LazySessionLog = dynamic(() => import("./SessionLog").then((m) => ({ default: m.SessionLog })), { ssr: false })
const LazyFactoryCompanion = dynamic(() => import("../factory/FactoryCompanion").then((m) => ({ default: m.FactoryCompanion })), { ssr: false })

function Log({ id, threadId }: { id: string; threadId: string }) {
  return <LazySessionLog key={threadId} threadId={threadId} isShown={useIsContentShown(id)} />
}

/** `path` is the thread's id. */
const sessionLogView = defineSnapView({
  kind: "session-log",
  noun: "session log",
  icon: History,
  useTitle: ({ title }) => title ?? "Session log",
  render: ({ id, path }) => <Log id={id} threadId={path} />,
  showsFile: false,
})

function FactoryPage({ id }: { id: string }) {
  return <LazyFactoryCompanion isShown={useIsContentShown(id)} />
}

/** The factory's companion: follows the session in front, so its `path` is "". */
export const sessionWorkView = defineSnapView({
  kind: "session-work",
  noun: "session work",
  icon: History,
  useTitle: () => "Work",
  render: ({ id }) => <FactoryPage id={id} />,
  showsFile: false,
})

export const showSessionLog = ({ key, title }: Pick<SessionRow, "key" | "title">): string => showContent(sessionLogView, { path: key, title })

/** Show the work of the session in front beside its chat; other tabs keep theirs. */
export function showSessionWork() {
  const tabId = frontTab.get()
  if (tabId === null) showContent(sessionWorkView, { path: "" })
  else showOwnBeside(sessionWorkView.kind, { path: "", projectSlug: null }, tabId)
}

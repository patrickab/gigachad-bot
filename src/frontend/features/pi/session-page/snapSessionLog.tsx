// A session's work and log, beside a chat: of a picked session, or of the one in front while the factory is open.
"use client"

import dynamic from "next/dynamic"
import { History } from "lucide-react"
import { LIBRARY_CLASS, LibraryNote } from "@/components/ui/Library"
import { frontTab, showContent, useIsContentShown } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { showOwnBeside } from "@/components/ui/snap-view/openViews"
import { useStore } from "@/hooks/useStore"
import type { SessionRow } from "@/lib/client"
import { frontThread } from "../frontThread"

const LazySessionLog = dynamic(() => import("./SessionLog").then((m) => ({ default: m.SessionLog })), { ssr: false })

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

function WorkInFront({ id }: { id: string }) {
  const threadId = useStore(frontThread, (thread) => thread?.threadId ?? null)
  if (threadId === null) return <div className={LIBRARY_CLASS}><LibraryNote>No session is open.</LibraryNote></div>
  return <Log id={id} threadId={threadId} />
}

/** The factory's companion: follows the session in front, so its `path` is "". */
export const sessionWorkView = defineSnapView({
  kind: "session-work",
  noun: "session work",
  icon: History,
  useTitle: () => "Work",
  render: ({ id }) => <WorkInFront id={id} />,
  showsFile: false,
})

export const showSessionLog = ({ key, title }: Pick<SessionRow, "key" | "title">): string => showContent(sessionLogView, { path: key, title })

/** Show the work of the session in front beside its chat; other tabs keep theirs. */
export function showSessionWork() {
  const tabId = frontTab.get()
  if (tabId === null) showContent(sessionWorkView, { path: "" })
  else showOwnBeside(sessionWorkView.kind, { path: "", projectSlug: null }, tabId)
}

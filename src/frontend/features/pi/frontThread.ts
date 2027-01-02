// The agent thread in front, for the left sidebar's overviews, which lie outside every tab.
// Another kind of tab leaves the last thread in place, so an overview stays readable.
"use client"

import { useCallback, useContext, useEffect } from "react"
import { ShowTabContext, useTabActive, useTabId } from "@/contexts/TabContext"
import { frontTab } from "@/components/ui/snap-view/content"
import { useOpenFile } from "@/features/editor/FilePanel"
import { createStore } from "@/lib/store"

export interface FrontThread {
  /** The tab it shows in. */
  tabId: string | null
  /** Null for a chat that was not started yet. */
  threadId: string | null
  /** The folder the thread is shown under: the main checkout for one in a worktree. */
  repo: string
  /** Whether it started waves or plans in its chat, null until that is known. */
  isFactorySession: boolean | null
  /** Puts a message into the thread's composer without sending it. */
  insert: (text: string) => void
  /** Opens the file beside the thread, whose tab comes to the front for it. */
  openFile: (path: string, line?: number) => void
}

export const frontThread = createStore<FrontThread | null>(null)

/** Publishes its thread while the tab around it is active. Render inside the tab's file panel; `insert` must be stable. */
export function PublishFrontThread({ threadId, repo, isFactorySession, insert }: Omit<FrontThread, "openFile" | "tabId">): null {
  const isActive = useTabActive()
  const tabId = useTabId()
  const showTab = useContext(ShowTabContext)
  const openBeside = useOpenFile()
  const openFile = useCallback((path: string, line?: number) => {
    if (tabId !== null && frontTab.get() !== tabId) showTab?.(tabId)
    openBeside(path, line)
  }, [tabId, showTab, openBeside])
  useEffect(() => {
    if (isActive) frontThread.set({ tabId, threadId, repo, isFactorySession, insert, openFile })
  }, [isActive, tabId, threadId, repo, isFactorySession, insert, openFile])
  // Its tab is gone or shows another thread: nothing may write into it any more
  useEffect(() => () => {
    if (frontThread.get()?.insert === insert) frontThread.set(null)
  }, [insert])
  return null
}

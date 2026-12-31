// When the overview of a session stands in place of its chat.
"use client"

import { useEffect, useRef } from "react"
import { leaveMode, uncoverTab } from "@/components/ui/snap-view/sidebarTools"
import { piThreadOf, useTabActive, useTabValue } from "@/contexts/TabContext"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useStore } from "@/hooks/useStore"
import { leaveOverview, showOverview, shownOverviews } from "./shownOverviews"

/**
 * Whether the overview is shown. Entering a session with a report opens it, Escape leads to the chat alone.
 * Not for a search hit (`isSearching`), which is in the chat, nor for the chat beside a file.
 */
export function useOverviewOnEntry(threadId: string, isSearching: boolean): boolean {
  const isActive = useTabActive()
  const tab = useTabValue()?.tab
  const isSession = tab !== undefined && piThreadOf(tab) === threadId
  const briefings = useBriefings(isActive)
  const isShown = useStore(shownOverviews, (shown) => shown[threadId] === true)
  const isEntering = useRef(true)

  useEffect(() => {
    if (!isActive) isEntering.current = true
  }, [isActive])
  useEffect(() => {
    if (!isActive || !briefings || !isEntering.current) return
    isEntering.current = false
    if (briefings[threadId] && isSession && !isSearching) showOverview(threadId)
    else leaveOverview(threadId)
  }, [isActive, briefings, isSearching, isSession, threadId])
  useEffect(() => {
    if (isSearching) leaveOverview(threadId)
  }, [isSearching, threadId])
  useEffect(() => () => {
    isEntering.current = true
    leaveOverview(threadId)
  }, [threadId])

  // The tab's mode may still be open from the session before
  useEscapeLayer(() => {
    if (uncoverTab()) return
    leaveOverview(threadId)
    leaveMode()
  }, isShown && isActive)
  return isShown
}

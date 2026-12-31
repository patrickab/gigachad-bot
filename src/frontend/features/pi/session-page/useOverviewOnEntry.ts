// When the overview of a session stands in place of its chat.
"use client"

import { useEffect, useRef } from "react"
import { leaveMode, returnToDefaultView, uncoverTab } from "@/components/ui/snap-view/sidebarTools"
import { piThreadOf, useTabActive, useTabValue } from "@/contexts/TabContext"
import { isWaiting } from "@/features/threads/sessionHistory"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { useStore } from "@/hooks/useStore"
import { enterFromOverview } from "../factory/snapFactoryView"
import { leaveOverview, showOverview, shownOverviews } from "./shownOverviews"

/**
 * Whether the overview is shown. Entering a session where something waits for the user opens it. Enter leads to the chat with its work beside it, Escape to the chat alone.
 * Once nothing waits any more the chat is back.
 * Not for a search hit (`isSearching`), which is in the chat, nor for the chat beside a file.
 */
export function useOverviewOnEntry(threadId: string, isSearching: boolean): boolean {
  const isActive = useTabActive()
  const tab = useTabValue()?.tab
  const isSession = tab !== undefined && piThreadOf(tab) === threadId
  const briefings = useBriefings(isActive)
  const isShown = useStore(shownOverviews, (shown) => shown[threadId] === true)
  const isEntering = useRef(true)
  const hasWaiting = isWaiting(briefings?.[threadId])

  useEffect(() => {
    if (!isActive) isEntering.current = true
  }, [isActive])
  useEffect(() => {
    if (!isActive || !briefings || !isEntering.current) return
    isEntering.current = false
    if (hasWaiting && isSession && !isSearching) showOverview(threadId)
    else leaveOverview(threadId)
  }, [isActive, briefings, hasWaiting, isSearching, isSession, threadId])
  useEffect(() => {
    if (isSearching || (briefings && !hasWaiting)) leaveOverview(threadId)
  }, [isSearching, briefings, hasWaiting, threadId])
  useEffect(() => () => {
    isEntering.current = true
    leaveOverview(threadId)
  }, [threadId])

  // The tab's mode may still be open from the session before
  useEscapeLayer(() => {
    if (uncoverTab()) return
    leaveOverview(threadId)
    // Without a mode, a page opened from the overview may still show in the side panel
    if (!leaveMode()) returnToDefaultView()
  }, isShown && isActive)
  usePlainKeys({ enter: isShown ? () => enterFromOverview(threadId) : undefined })
  return isShown
}

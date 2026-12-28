// Tells the performance records what the tab in front shows, and once the first tab's content is there, that the app is loaded.
// - Content counts as there once no `LoadingPlaceholder` is left in it; a thread once its live state is read
"use client"

import { useEffect } from "react"
import { piThreadOf, shownItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { parseFactoryPath } from "@/features/factory/items"
import { liveThread } from "@/lib/client"
import { interactionPainted, showSurface, type Surface } from "@/lib/perf"

let isAppLoaded = false

/** Null where the item's view names its surface itself. */
function surfaceToName(item: WorkspaceItem | null, isEmptyChat: boolean): Surface | null {
  switch (item?.kind) {
    case undefined: return isEmptyChat ? "start" : null
    case "pi": return item.pi?.threadId || item.pi?.sessionId ? null : "start"
    case "canvas": case "architecture": return "canvas"
    case "document": return "document"
    case "workbench": return "workbench"
    case "plugin": return "plugin"
    case "changelog": case "view": return "other"
    case "factory": return parseFactoryPath(item.path).taskId ? "task" : null
    case "diff": return null
  }
}

/** Call `report` once `isTrue`, now or after a change `subscribe` tells; returns what stops the wait. */
function whenTrue(isTrue: () => boolean, subscribe: (listener: () => void) => () => void, report: () => void): (() => void) | undefined {
  if (isTrue()) {
    report()
    return undefined
  }
  const stop = subscribe(() => {
    if (!isTrue()) return
    stop()
    report()
  })
  return stop
}

function whenThreadLoaded(threadId: string, report: () => void) {
  const { store } = liveThread(threadId)
  return whenTrue(() => store.get().isLoaded, store.subscribe, report)
}

function whenContentDrawn(main: HTMLElement, report: () => void) {
  const isDrawn = () => {
    const surface = main.querySelector("[data-workspace-surface]")
    return !!surface?.hasChildNodes() && !surface.querySelector("[data-loading-placeholder]")
  }
  const onMutation = (listener: () => void) => {
    const observer = new MutationObserver(listener)
    observer.observe(main, { childList: true, subtree: true })
    return () => observer.disconnect()
  }
  return whenTrue(isDrawn, onMutation, report)
}

/**
 * Record the enclosing tab while it is in front, `main` being the element that holds its surface.
 * - `main` must be state: it arrives in the commit that replaces the blank tab of the start, which never counts as loaded
 */
export function useTabRecording(main: HTMLElement | null, { isEmptyChat, isChatLoading }: { isEmptyChat: boolean; isChatLoading: boolean }) {
  const { tab, isActive } = useTab()
  const item = shownItem(tab)
  const surface = surfaceToName(item, isEmptyChat)
  useEffect(() => isActive && surface ? showSurface(surface) : undefined, [isActive, surface])

  const threadId = piThreadOf(tab)
  const isWaitingForChat = item === null && isChatLoading
  useEffect(() => {
    if (isAppLoaded || !isActive || !main || isWaitingForChat) return
    const report = () => {
      isAppLoaded = true
      interactionPainted("app_load", "ready")
    }
    return threadId ? whenThreadLoaded(threadId, report) : whenContentDrawn(main, report)
  }, [isActive, main, threadId, isWaitingForChat])
}

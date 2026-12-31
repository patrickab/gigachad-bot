// Opens what is picked in an overview beside the tab in front, and tells which of it is on screen.
"use client"

import { useEffect } from "react"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import type { SnapViewKind } from "./defineSnapView"
import { openViews, showBeside, showOnStage, SIDEBAR_DOCK, tabViewId, type OpenView, type SnapParams } from "./openViews"

/** Id of the tab in front, null before there is one; set by the app. */
export const frontTab = createStore<string | null>(null)

/** One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open. */
export const stepOutOfTab = createStore<(() => void) | null>(null)

/** Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without a tab. Returns the view's id. */
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string {
  return showBeside(kind, { projectSlug: null, ...params }, frontTab.get())
}

/** Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab. */
export function showStage({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">) {
  const tabId = frontTab.get()
  if (tabId === null) showBeside(kind, { projectSlug: null, ...params }, null)
  else showOnStage(kind, { projectSlug: null, ...params }, tabId)
}

/** The `path` of `kind` last opened beside the tab in front or in a window, null without one. */
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null {
  const tabId = useStore(frontTab)
  return useStore(openViews, (views) => views.findLast((view) => view.kind === kind && !view.isStage && (view.dockedIn === null || view.dockedIn === tabId))?.path ?? null)
}

/** Views docked in a tab whose side panel shows something else or is collapsed. */
const coveredViews = createStore<ReadonlySet<string>>(new Set())

/** The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any. */
export function useFrontContent(kinds: readonly string[]): OpenView | null {
  const tabId = useStore(frontTab)
  const covered = useStore(coveredViews)
  return useStore(openViews, (views) => {
    const candidates = views.filter((view) => kinds.includes(view.kind) && !view.isStage && (view.dockedIn === null || view.dockedIn === tabId))
    return candidates.findLast((view) => !covered.has(view.id)) ?? candidates.at(-1) ?? null
  })
}

/** Reports from a side panel whether something covers the view `id` docked in it. */
export function useReportCovered(id: string, isCovered: boolean) {
  useEffect(() => {
    if (!isCovered) return
    coveredViews.set(new Set(coveredViews.get()).add(id))
    return () => coveredViews.set(new Set([...coveredViews.get()].filter((other) => other !== id)))
  }, [id, isCovered])
}

/** Whether a view of `kind` can be seen beside the tab in front. */
export function isContentInSight({ kind }: SnapViewKind): boolean {
  const covered = coveredViews.get()
  return openViews.get().some((view) => view.kind === kind && !view.isStage && (view.dockedIn === null || view.dockedIn === frontTab.get()) && !covered.has(view.id))
}

/** Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel. */
export function useIsContentShown(id: string): boolean {
  const tabId = useStore(frontTab)
  const isCovered = useStore(coveredViews, (covered) => covered.has(id))
  const isInFront = useStore(openViews, (views) => {
    if (tabId !== null && id === tabViewId(tabId)) return true
    const dockedIn = views.find((view) => view.id === id)?.dockedIn
    return dockedIn === null || dockedIn === SIDEBAR_DOCK || dockedIn === tabId
  })
  return isInFront && !isCovered
}

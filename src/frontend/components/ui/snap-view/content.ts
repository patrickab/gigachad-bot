// Overviews at the left, content at the right: what is picked in an overview (a tool of the sidebar) opens in the side panel of the tab in front.
// - `showContent` opens it; `useShownContent` tells the overview which of its entries is on screen, to mark it
// - The app names the tab in front (`frontTab`); without one the content opens as a window
"use client"

import { useEffect } from "react"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import type { SnapViewKind } from "./defineSnapView"
import { openViews, showBeside, SIDEBAR_DOCK, tabViewId, type OpenView, type SnapParams } from "./openViews"

/** Id of the tab in front, null before there is one. */
export const frontTab = createStore<string | null>(null)

/** Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id. */
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string {
  return showBeside(kind, { projectSlug: null, ...params }, frontTab.get())
}

/** The `path` of `kind` last opened beside the tab in front or in a window, null without one. */
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null {
  const tabId = useStore(frontTab)
  return useStore(openViews, (views) => views.findLast((view) => view.kind === kind && (view.dockedIn === null || view.dockedIn === tabId))?.path ?? null)
}

/** Views docked in a tab whose side panel shows something else or is collapsed. */
const coveredViews = createStore<ReadonlySet<string>>(new Set())

/** Of several `kinds` one overview opens: the view on screen that came to the front last, null without one. */
export function useFrontContent(kinds: readonly string[]): OpenView | null {
  const tabId = useStore(frontTab)
  const covered = useStore(coveredViews)
  return useStore(openViews, (views) => {
    const candidates = views.filter((view) => kinds.includes(view.kind) && (view.dockedIn === null || view.dockedIn === tabId))
    return candidates.findLast((view) => !covered.has(view.id)) ?? candidates.at(-1) ?? null
  })
}

/** The side panel tells whether it covers the view `id` docked in it. */
export function useReportCovered(id: string, isCovered: boolean) {
  useEffect(() => {
    if (!isCovered) return
    coveredViews.set(new Set(coveredViews.get()).add(id))
    return () => coveredViews.set(new Set([...coveredViews.get()].filter((other) => other !== id)))
  }, [id, isCovered])
}

/** Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel, where it need not refresh. */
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

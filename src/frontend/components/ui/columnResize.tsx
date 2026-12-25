// Width the user drags by a box's side edges, kept in localStorage: the chat column's, shared by chats, agent sessions and diffs.
// - The drag captures the pointer on the strip (`lib/pointer.ts`): a release over an embedded page would otherwise be lost
"use client"

import { useCallback, useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

/** Default chat column width, also the narrowest a dragged column gets. */
export const CHAT_COLUMN_MAX_PX = 960

export type ResizeStart = (e: ReactPointerEvent<HTMLElement>, side: "left" | "right") => void

/** A centered box whose width the user drags, kept in localStorage. */
export interface ResizableWidth {
  storageKey: string
  /** CSS selector of the box, found from a drag strip with `closest`. Its parent element bounds the width. */
  boxSelector: string
  defaultPx: number
  minPx: number
}

/**
 * The width the user dragged for `box`, kept in `localStorage` under `box.storageKey`.
 *
 * - `width` is `defaultPx` until an edge is dragged, or when the stored value is below `minPx`
 * - `startResize` goes on an edge's `onPointerDown`: both sides move equally, within `minPx` and the box's parent width
 * - The box is the closest `boxSelector` of the dragged edge
 */
export function useResizableWidth(box: ResizableWidth): { width: number; startResize: ResizeStart } {
  const { storageKey, boxSelector, defaultPx, minPx } = box
  const [stored, store] = useStoredString(storageKey)
  const parsed = Number(stored)
  const isStoredWidthValid = stored !== null && Number.isFinite(parsed) && parsed >= minPx
  const width = isStoredWidthValid ? parsed : defaultPx
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => stopDrag.current?.(), [])
  const startResize = useCallback<ResizeStart>((e, side) => {
    const element = e.currentTarget.closest<HTMLElement>(boxSelector)
    const bounds = element?.parentElement
    if (e.button !== 0 || !element || !bounds) return
    e.preventDefault()
    const startX = e.clientX
    const startWidth = element.offsetWidth
    const sign = side === "right" ? 2 : -2
    stopDrag.current?.()
    stopDrag.current = capturePointerDrag(e.currentTarget, e.pointerId, {
      onMove: (moved) => {
        const next = startWidth + sign * (moved.clientX - startX)
        const maxPx = Math.max(bounds.clientWidth, minPx)
        store(String(Math.round(Math.min(maxPx, Math.max(minPx, next)))))
      },
    })
  }, [boxSelector, minPx, store])
  return { width, startResize }
}

const CHAT_COLUMN: ResizableWidth = {
  storageKey: DEVICE_SETTINGS.chatColumnWidth.key,
  boxSelector: "[data-chat-column]",
  defaultPx: CHAT_COLUMN_MAX_PX,
  minPx: CHAT_COLUMN_MAX_PX,
}

/** The chat column width, shared by every chat and Pi session: the `[data-chat-column]` box, never narrower than its default. */
export function useColumnWidth(): { width: number; startResize: ResizeStart } {
  return useResizableWidth(CHAT_COLUMN)
}

/** Drag strips on a card's side edges, lit on hover like the sidebars' (`SidePanel`); the card's wrapper must be `relative`. */
export function ResizeEdges({ onResizeStart }: { onResizeStart?: ResizeStart }) {
  if (!onResizeStart) return null
  return (["left", "right"] as const).map((side) => (
    <div
      key={side}
      aria-hidden="true"
      onPointerDown={(e) => onResizeStart(e, side)}
      className={`absolute inset-y-3 z-10 w-1.5 cursor-col-resize touch-none rounded-full transition-colors hover:bg-hover active:bg-hover ${side === "left" ? "left-0" : "right-0"}`}
    />
  ))
}

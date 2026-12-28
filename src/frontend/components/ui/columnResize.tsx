// Lets the user drag the width of a centered box, such as the chat column, by its side edges and remembers it on this device.
"use client"

import { useCallback, useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

/** Default width of the chat column, also its narrowest. */
export const CHAT_COLUMN_MAX_PX = 960

export type ResizeStart = (e: ReactPointerEvent<HTMLElement>, side: "left" | "right") => void

export interface ResizableWidth {
  storageKey: string
  /** CSS selector of the box, which holds its drag strips. Its parent element bounds the width. */
  boxSelector: string
  defaultPx: number
  minPx: number
}

/** The width the user dragged for `box`, else its default. `startResize` goes on an edge's `onPointerDown`; both sides move equally. */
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

/** The width shared by every `[data-chat-column]` box. */
export function useColumnWidth(): { width: number; startResize: ResizeStart } {
  return useResizableWidth(CHAT_COLUMN)
}

/** Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`. */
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

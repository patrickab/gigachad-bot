// Lets the user drag the width of the centered chat column by its side edges and remembers it on this device.
"use client"

import { useCallback, useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

/** Default width of the chat column, also its narrowest. */
const CHAT_COLUMN_MIN_PX = 960

export type ResizeStart = (e: ReactPointerEvent<HTMLElement>, side: "left" | "right") => void

/**
 * The width shared by every `[data-chat-column]` box, at most that of its parent.
 * `startResize` goes on an edge's `onPointerDown`; both sides move equally.
 */
export function useColumnWidth(): { width: number; startResize: ResizeStart } {
  const [stored, store] = useStoredString(DEVICE_SETTINGS.chatColumnWidth.key)
  const parsed = Number(stored)
  const isStoredWidthValid = stored !== null && Number.isFinite(parsed) && parsed >= CHAT_COLUMN_MIN_PX
  const width = isStoredWidthValid ? parsed : CHAT_COLUMN_MIN_PX
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => stopDrag.current?.(), [])
  const startResize = useCallback<ResizeStart>((e, side) => {
    const element = e.currentTarget.closest<HTMLElement>("[data-chat-column]")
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
        const maxPx = Math.max(bounds.clientWidth, CHAT_COLUMN_MIN_PX)
        store(String(Math.round(Math.min(maxPx, Math.max(CHAT_COLUMN_MIN_PX, next)))))
      },
    })
  }, [store])
  return { width, startResize }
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

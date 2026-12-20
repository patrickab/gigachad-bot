"use client"

import { useCallback, type PointerEvent as ReactPointerEvent } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

/** Default chat column width, also the narrowest a dragged column gets. */
export const CHAT_COLUMN_MAX_PX = 960

export type ResizeStart = (e: ReactPointerEvent, side: "left" | "right") => void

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
  const startResize = useCallback<ResizeStart>((e, side) => {
    const element = e.currentTarget.closest<HTMLElement>(boxSelector)
    const bounds = element?.parentElement
    if (!element || !bounds) return
    e.preventDefault()
    const startX = e.clientX
    const startWidth = element.offsetWidth
    const sign = side === "right" ? 2 : -2
    const move = (ev: PointerEvent) => {
      const next = startWidth + sign * (ev.clientX - startX)
      const maxPx = Math.max(bounds.clientWidth, minPx)
      store(String(Math.round(Math.min(maxPx, Math.max(minPx, next)))))
    }
    const up = () => {
      window.removeEventListener("pointermove", move)
      window.removeEventListener("pointerup", up)
    }
    window.addEventListener("pointermove", move)
    window.addEventListener("pointerup", up)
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

export type HeightResizeStart = (e: ReactPointerEvent) => void

/** A box whose most height the user drags by its upper edge, kept in localStorage. */
export interface ResizableHeight {
  storageKey: string
  /** CSS selector of the box, found from the drag strip with `closest`. */
  boxSelector: string
  minPx: number
  /** The most height as a share of `window.innerHeight` (0..1). */
  maxViewportShare: number
}

/** `maxHeight`: px, null until dragged (or a stored value that is no number or below `minPx`): the box keeps its own CSS limit. */
export function useResizableHeight(box: ResizableHeight): { maxHeight: number | null; startResize: HeightResizeStart } {
  const { storageKey, boxSelector, minPx, maxViewportShare } = box
  const [stored, store] = useStoredString(storageKey)
  const parsed = Number(stored)
  const isStoredHeightValid = stored !== null && Number.isFinite(parsed) && parsed >= minPx
  const maxHeight = isStoredHeightValid ? parsed : null
  const startResize = useCallback<HeightResizeStart>((e) => {
    const element = e.currentTarget.closest<HTMLElement>(boxSelector)
    if (!element) return
    e.preventDefault()
    const startY = e.clientY
    const startHeight = element.offsetHeight
    const move = (ev: PointerEvent) => {
      const next = startHeight + (startY - ev.clientY)
      const maxPx = Math.max(maxViewportShare * window.innerHeight, minPx)
      store(String(Math.round(Math.min(maxPx, Math.max(minPx, next)))))
    }
    const up = () => {
      window.removeEventListener("pointermove", move)
      window.removeEventListener("pointerup", up)
    }
    window.addEventListener("pointermove", move)
    window.addEventListener("pointerup", up)
  }, [boxSelector, minPx, maxViewportShare, store])
  return { maxHeight, startResize }
}

/** An invisible drag strip on a box's upper edge; the box must be `relative`. */
export function ResizeTopEdge({ onResizeStart }: { onResizeStart?: HeightResizeStart }) {
  if (!onResizeStart) return null
  return (
    <div
      aria-hidden="true"
      onPointerDown={onResizeStart}
      className="absolute top-0 left-0 right-0 z-10 h-2 cursor-row-resize touch-none"
    />
  )
}

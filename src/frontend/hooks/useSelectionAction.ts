// The text selected inside a container, as the caller reads it, for a floating action beside the selection.
// Scrolling and resizing clear it, as they would strand the action.
"use client"

import { useCallback, useRef, useState, type RefObject } from "react"
import { useEventListener } from "@/hooks/useEventListener"

/** Bounds of the last line `range` selects, where a floating action goes. */
export function lastLineBounds(range: Range): DOMRect {
  return [...range.getClientRects()].findLast((rect) => rect.width > 0 && rect.height > 0) ?? range.getBoundingClientRect()
}

interface SelectionAction<T> { selected: T | null; clear: () => void }

function useSelectedUntilMoved<T>() {
  const [selected, setSelected] = useState<T | null>(null)
  const clear = useCallback(() => setSelected(null), [])
  useEventListener("window", "scroll", clear, { capture: true })
  useEventListener("window", "resize", clear)
  return { selected, setSelected, clear }
}

function useRelease(containerRef: RefObject<HTMLElement | null>, onRelease: () => void) {
  useEventListener(containerRef, "pointerup", onRelease)
  useEventListener(containerRef, "keyup", onRelease)
}

/** The selection as `read` answers it while it is being made, null as soon as `read` rejects it. */
export function useLiveSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T> {
  const { selected, setSelected, clear } = useSelectedUntilMoved<T>()
  const capture = () => setSelected(containerRef.current && read(containerRef.current))
  useEventListener("document", "selectionchange", capture)
  useRelease(containerRef, capture)
  return { selected, clear }
}

/** The selection once the pointer or key that made it is released. It stays when `read` rejects a later one, and goes when it collapses. */
export function useReleasedSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T> {
  const { selected, setSelected, clear } = useSelectedUntilMoved<T>()
  const hasChanged = useRef(false)
  useEventListener("document", "selectionchange", () => {
    hasChanged.current = true
    if (window.getSelection()?.isCollapsed) clear()
  })
  useRelease(containerRef, () => {
    // A press that leaves the selection alone, e.g. on a scrollbar, brings no action back
    if (!containerRef.current || !hasChanged.current) return
    hasChanged.current = false
    const found = read(containerRef.current)
    if (found !== null) setSelected(found)
  })
  return { selected, clear }
}

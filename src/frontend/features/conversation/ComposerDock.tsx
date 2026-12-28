// Floats the message box over its conversation: at the bottom, or lifted under a greeting while it is empty.
import { useEffect, useState, type ReactNode } from "react"
import { anchorScene } from "deepfocus-ambient"
import { useElementSize } from "@/hooks/useElementSize"

const BOTTOM_GAP_PX = 16
/** Share of the column's height from its bottom to an empty conversation's composer: slightly below the middle. */
const EMPTY_CENTER_FROM_BOTTOM = 0.45
const EMPTY_GREETING = "What's on your mind?"
const DOCK_PADDING_BOTTOM_PX = 24
// The lifted box floats just above the backdrop's haze
const HORIZON_BELOW_COMPOSER_PX = 30

// A launch moves the composer across half the column: a long, decelerating glide, not the 150ms of a small state change
const LAUNCH_GLIDE_CLASS = "transition-transform duration-[420ms] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none"

export interface ComposerDockLayout {
  /** For the column the composer floats in: `relative` and as tall as the conversation's area. */
  mountColumn: (element: HTMLDivElement | null) => void
  mountInputArea: (element: HTMLDivElement | null) => void
  /** Padding below the scrolling turns, so the last one clears the composer. */
  paddingBottom: number
  lift: number
  showGreeting: boolean
}

/**
 * The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop to it.
 * A conversation still loading must not count as `empty`.
 */
export function useComposerDock(empty: boolean): ComposerDockLayout {
  // Callback refs kept in state, not ref objects: the layout is read during render, which ref objects forbid
  const [column, mountColumn] = useState<HTMLDivElement | null>(null)
  const [inputArea, mountInputArea] = useState<HTMLDivElement | null>(null)
  // Preserve composer spacing while hidden so returning tabs do not jump.
  const inputAreaSize = useElementSize(inputArea)
  const [inputAreaHeight, setInputAreaHeight] = useState(0)
  if (inputAreaSize.height > 0 && inputAreaSize.height !== inputAreaHeight) setInputAreaHeight(inputAreaSize.height)
  const columnHeight = useElementSize(column).height
  const lift = empty && columnHeight > 0 ? Math.max(0, columnHeight * EMPTY_CENTER_FROM_BOTTOM - inputAreaHeight / 2) : 0
  const isLifted = lift > 0 && inputAreaHeight > 0
  useEffect(() => {
    if (!isLifted || !column) return
    return anchorScene(() => {
      const box = column.getBoundingClientRect()
      if (box.height === 0) return null
      const boxBottom = box.bottom - lift - DOCK_PADDING_BOTTOM_PX
      return {
        horizonY: boxBottom + HORIZON_BELOW_COMPOSER_PX,
        lightX: box.left + box.width / 2,
        lightY: boxBottom - (inputAreaHeight - DOCK_PADDING_BOTTOM_PX) / 2,
      }
    })
  }, [isLifted, column, lift, inputAreaHeight])
  // The greeting waits for the measured, centered composer, so it never flashes at the bottom
  return { mountColumn, mountInputArea, paddingBottom: inputAreaHeight + BOTTOM_GAP_PX, lift, showGreeting: isLifted }
}

/** The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases its move. */
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode }) {
  const { mountInputArea, lift, showGreeting } = dock
  return (
    <div
      ref={mountInputArea}
      className={`absolute bottom-0 left-0 right-0 z-10 pointer-events-none ${animate ? LAUNCH_GLIDE_CLASS : ""}`}
      style={{ transform: `translateY(${-lift}px)` }}
    >
      <p
        aria-hidden={!showGreeting}
        className={`absolute inset-x-0 bottom-full mb-5 text-center text-lg text-ink-subtle transition-[opacity,transform] duration-200 ease-out motion-reduce:transition-none ${showGreeting ? "opacity-100" : "-translate-y-2 opacity-0"}`}
      >
        {EMPTY_GREETING}
      </p>
      <div className="relative px-4" style={{ paddingBottom: DOCK_PADDING_BOTTOM_PX }}>
        {children}
      </div>
    </div>
  )
}

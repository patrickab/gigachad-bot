// Document and editor as one surface: the seam between them moves, and its grip pulls them apart like a rubber band.
"use client"

import { useEffect, useRef, type PointerEvent, type ReactNode } from "react"
import { animate, motion, useMotionValue, useTransform } from "framer-motion"
import { isResizing, SNAP_OUT_PX, stretched } from "@/components/ui/center"
import { SIDEBAR_CARD_CLASS } from "@/components/ui/SidePanel"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn } from "@/lib/utils"

const MIN_HALF_PX = 240
const GRIP = { width: 3, height: 28 }
/** The gap at which the halves tear apart. */
const TORN_GAP_PX = stretched(SNAP_OUT_PX)
/** Travel below this is a click. */
const CLICK_PX = 4
const SNAP_BACK = { type: "spring", stiffness: 600, damping: 38 } as const

export function JoinedHalves({ document, editor, onTear }: { document: ReactNode; editor: ReactNode; onTear: () => void }) {
  const area = useRef<HTMLDivElement>(null)
  const wasPulled = useRef(false)
  /** Ends the running drag, null while there is none. */
  const stopDrag = useRef<(() => void) | null>(null)
  // The halves can part by key during a drag, whose end then goes unheard
  useEffect(() => () => stopDrag.current?.(), [])
  const [share, setShare] = useDeviceSetting(DEVICE_SETTINGS.workbenchSplitShare)
  /** Signed: the half on the side of the pull follows the hand, the other one stays. */
  const pullShift = useMotionValue(0)
  const documentShift = useTransform(pullShift, (px) => Math.min(0, px))
  const editorShift = useTransform(pullShift, (px) => Math.max(0, px))
  const bandShift = useTransform(pullShift, (px) => px / 2)
  const bandWidth = useTransform(pullShift, (px) => GRIP.width + Math.abs(px))
  const bandHeight = useTransform(pullShift, (px) => GRIP.height * (1 - 0.8 * Math.min(1, Math.abs(px) / TORN_GAP_PX)))
  const bandOpacity = useTransform(pullShift, [-TORN_GAP_PX, 0, TORN_GAP_PX], [0.4, 1, 0.4])
  // One card at rest; it gives way as the halves tear apart, so their travel is not clipped.
  const surfaceOpacity = useTransform(pullShift, [-TORN_GAP_PX, 0, TORN_GAP_PX], [0, 1, 0])

  const moveSeam = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !area.current) return
    event.preventDefault()
    const { left, width } = area.current.getBoundingClientRect()
    const minShare = Math.min(0.5, MIN_HALF_PX / width)
    isResizing.set(true)
    const release = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "col-resize",
      onEnd: () => stopDrag.current?.(),
      onMove: (moved) => setShare(Math.min(1 - minShare, Math.max(minShare, (moved.clientX - left) / width))),
    })
    stopDrag.current = () => {
      stopDrag.current = null
      release()
      isResizing.set(false)
    }
  }

  const pull = (event: PointerEvent<HTMLButtonElement>) => {
    if (event.button !== 0) return
    event.preventDefault()
    const startX = event.clientX
    wasPulled.current = false
    const stop = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "grabbing",
      onMove: (moved) => {
        const travel = moved.clientX - startX
        const pulled = Math.abs(travel)
        if (pulled > CLICK_PX) wasPulled.current = true
        pullShift.set(Math.sign(travel) * stretched(pulled))
        if (pulled < SNAP_OUT_PX) return
        stop()
        onTear()
      },
      onEnd: () => { animate(pullShift, 0, SNAP_BACK) },
    })
    stopDrag.current = stop
  }

  return (
    <div ref={area} className="relative flex min-w-0 flex-1">
      <motion.div aria-hidden style={{ opacity: surfaceOpacity }} className={cn(SIDEBAR_CARD_CLASS, "pointer-events-none absolute inset-0")} />
      <motion.div style={{ x: documentShift, width: `${share * 100}%` }} className="relative flex min-w-0 shrink-0 flex-col overflow-hidden rounded-l-2xl bg-surface">{document}</motion.div>
      <motion.div style={{ x: editorShift }} className="relative flex min-w-0 flex-1 flex-col overflow-hidden rounded-r-2xl bg-surface">{editor}</motion.div>
      <div className="absolute inset-y-0 z-10 w-0" style={{ left: `${share * 100}%` }}>
        <div aria-hidden className="absolute inset-y-0 -left-px w-px bg-divider" />
        <div role="separator" aria-orientation="vertical" aria-label="Resize document and editor" onPointerDown={moveSeam} onDoubleClick={() => setShare(DEVICE_SETTINGS.workbenchSplitShare.fallback)}
          className="absolute inset-y-0 -left-1 w-2 cursor-col-resize touch-none transition-colors hover:bg-hover active:bg-hover" />
        <button type="button" aria-label="Pull apart, chat in the center (Alt+1)" title="Pull apart" onPointerDown={pull} onClick={() => { if (!wasPulled.current) onTear() }}
          className="group absolute -left-3 top-1/2 flex h-20 w-6 -translate-y-1/2 cursor-grab touch-none items-center justify-center active:cursor-grabbing">
          <motion.span style={{ x: bandShift, width: bandWidth, height: bandHeight, opacity: bandOpacity }} className="shrink-0 rounded-full bg-divider-strong transition-colors group-hover:bg-ink-faint group-active:bg-divider-strong" />
        </button>
      </div>
    </div>
  )
}

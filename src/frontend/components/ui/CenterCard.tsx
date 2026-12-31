// A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right and back.
// What lies beneath fades, keeps its layout, and can be used again as soon as the card starts to leave.
"use client"

import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { motion, useReducedMotion } from "framer-motion"
import { cn } from "@/lib/utils"
import { SIDE_CARD_INSET_PX, SidePanel } from "./SidePanel"

/** For the surface a card may cover, the card directly follows it. */
export const CENTER_SURFACE_CLASS = "has-[+.covers-center]:invisible has-[+.slides-over-center]:opacity-0 has-[+.slides-over-center]:transition-[opacity,visibility] has-[+.slides-over-center]:duration-200 motion-reduce:transition-none!"
/** Hides the surface before it. */
export const COVERS_CENTER_CLASS = "covers-center"
export const OVER_CENTER_CLASS = "absolute inset-y-0 right-0"

/** Place of a card that is or was over the center, and what it does to the surface beneath. */
export function centerCardClass({ isOver, isLaidOver, isOpen }: { isOver: boolean; isLaidOver: boolean; isOpen: boolean }): string {
  return cn(isLaidOver && OVER_CENTER_CLASS, isOver && [COVERS_CENTER_CLASS, "slides-over-center"],
    // Seen until it is nearly gone
    isLaidOver && !isOpen && "delay-200")
}

/** Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way. `onShut` ends it. */
export function useLaidOver(isOver: boolean, isOpen: boolean): { isLaidOver: boolean; onShut: () => void } {
  const [isLaidOver, setLaidOver] = useState(false)
  if (isOver && !isLaidOver) setLaidOver(true)
  if (isOpen && !isOver && isLaidOver) setLaidOver(false)
  return { isLaidOver, onShut: () => setLaidOver(false) }
}

interface CenterViewProps {
  label: string
  isOpen: boolean
  onShut: () => void
  children: ReactNode
}

/** `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes. */
export function CenterCard({ label, isOpen, onShut, children }: CenterViewProps) {
  const card = useRef<HTMLElement>(null)
  const [centerWidth, setCenterWidth] = useState(0)
  useLayoutEffect(() => {
    const center = card.current?.parentElement
    if (!center) return
    const measure = () => {
      const { width } = center.getBoundingClientRect()
      // A hidden tab measures 0, its width stays
      if (width > 0) setCenterWidth(width)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(center)
    return () => observer.disconnect()
  }, [])
  return (
    <SidePanel ref={card} side="right" label={label} open={isOpen} onShut={onShut} isOverCenter
      width={Math.max(0, centerWidth - 2 * SIDE_CARD_INSET_PX.side)} className={centerCardClass({ isOver: isOpen, isLaidOver: true, isOpen })}>
      {children}
    </SidePanel>
  )
}

const CANVAS_FADE_S = 0.2

/** Like `CenterCard` for an endless drawing: no card, it fades in over the free middle and runs on beneath the sidebars. */
export function CenterCanvas({ label, isOpen, onShut, children }: CenterViewProps) {
  const reduceMotion = useReducedMotion()
  return (
    <motion.aside aria-label={label} data-center-canvas inert={!isOpen} style={{ inset: `${SIDE_CARD_INSET_PX.top}px ${SIDE_CARD_INSET_PX.side}px ${SIDE_CARD_INSET_PX.bottom}px` }}
      // Isolated: its z-indices stay under the sidebar cards
      className={cn("absolute isolate flex flex-col", isOpen && [COVERS_CENTER_CLASS, "slides-over-center"])}
      initial={{ opacity: 0 }} animate={{ opacity: isOpen ? 1 : 0 }} transition={{ duration: reduceMotion ? 0 : CANVAS_FADE_S }}
      onAnimationComplete={() => { if (!isOpen) onShut() }}>
      {children}
    </motion.aside>
  )
}

/** What a drawing in `region` spreads over: the whole app while it is the background of the middle, else its own box. */
export function canvasFrame(region: Element): Element {
  const isBackground = region.closest("[data-center-canvas]") !== null
  return (isBackground && region.closest("[data-canvas-frame]")) || region
}

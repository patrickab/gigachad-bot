// A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right and back.
// What lies beneath fades, keeps its layout, and can be used again as soon as the card starts to leave.
"use client"

import { useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react"
import { cn } from "@/lib/utils"
import { centerGrowth } from "./center"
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

/** Width of a `card` over the center, its parent. `onArrived` belongs to its `SidePanel`: from then on the card goes along with the center. */
export function useCenterCardWidth(card: RefObject<HTMLElement | null>, isOver: boolean): { width: number; onArrived: () => void } {
  const [centerWidth, setCenterWidth] = useState(0)
  const hasArrived = useRef(false)
  useLayoutEffect(() => {
    if (!isOver) hasArrived.current = false
  }, [isOver])
  useLayoutEffect(() => {
    const center = card.current?.parentElement
    if (!center) return
    const measure = () => {
      const { width } = center.getBoundingClientRect()
      // A hidden tab measures 0, its width stays
      if (width === 0) return
      // Sliding in while the left sidebar eases too, it heads for the width the center ends up with: its content is laid out once
      const growth = hasArrived.current ? 0 : centerGrowth.get()()
      setCenterWidth(Math.round(width + growth))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(center)
    const unsubscribe = centerGrowth.subscribe(measure)
    return () => {
      observer.disconnect()
      unsubscribe()
    }
  }, [card])
  return {
    width: Math.max(0, centerWidth - 2 * SIDE_CARD_INSET_PX.side),
    onArrived: () => { hasArrived.current = isOver },
  }
}

/** `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes. */
export function CenterCard({ label, isOpen, onShut, children }: { label: string; isOpen: boolean; onShut: () => void; children: ReactNode }) {
  const card = useRef<HTMLElement>(null)
  const { width, onArrived } = useCenterCardWidth(card, isOpen)
  return (
    <SidePanel ref={card} side="right" label={label} open={isOpen} onShut={onShut} onArrived={onArrived} isOverCenter
      width={width} className={centerCardClass({ isOver: isOpen, isLaidOver: true, isOpen })}>
      {children}
    </SidePanel>
  )
}

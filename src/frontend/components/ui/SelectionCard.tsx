// The floating card a `SelectionBubble` opens beside the selected text, shared by the PDF assistant's question and the cards of `passages/`.
"use client"

import { useRef, type CSSProperties, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"

const CARD_WIDTH_PX = 380
const CARD_GAP_PX = 8
/** Room a card needs below the selection before it flips above it. */
const CARD_MIN_ROOM_PX = 260

/** Below the selection, or above it when the viewport has too little room below. */
function cardPosition(bounds: DOMRect): CSSProperties {
  const left = Math.max(CARD_GAP_PX, Math.min(bounds.left, window.innerWidth - CARD_WIDTH_PX - CARD_GAP_PX))
  const roomBelow = window.innerHeight - bounds.bottom
  return roomBelow >= CARD_MIN_ROOM_PX || roomBelow >= bounds.top
    ? { left, top: bounds.bottom + CARD_GAP_PX, maxHeight: roomBelow - 2 * CARD_GAP_PX }
    : { left, bottom: window.innerHeight - bounds.top + CARD_GAP_PX, maxHeight: bounds.top - 2 * CARD_GAP_PX }
}

/**
 * A card at the selection's `bounds`, closed by Escape; `onPressOutside` (default: close) takes any press beside it, also the one
 * that starts the next selection. Portaled: native key and pointer events inside must not reach the selection listeners.
 */
export function SelectionCard({ bounds, label, quote, onClose, onPressOutside = onClose, isHidden = false, children }: {
  bounds: DOMRect
  label: string
  /** The selected text, clipped to two lines. */
  quote: string
  onClose: () => void
  onPressOutside?: () => void
  /** Keeps the card and what its content holds, unseen, e.g. while its tab is in the background. */
  isHidden?: boolean
  children: ReactNode
}) {
  const cardRef = useRef<HTMLDivElement>(null)
  useEscapeLayer(onClose)
  useEventListener("window", "pointerdown", (event) => {
    if (!cardRef.current?.contains(event.target as Node)) onPressOutside()
  }, { capture: true, active: !isHidden })
  return createPortal(
    <div
      ref={cardRef}
      role="dialog"
      aria-label={label}
      hidden={isHidden}
      style={{ ...cardPosition(bounds), width: CARD_WIDTH_PX }}
      data-passage-ui
      // Above floating views (`SnapWindows`)
      className="fixed z-[85] flex max-w-[calc(100vw-1rem)] flex-col overflow-hidden rounded-2xl border border-divider/50 bg-surface shadow-[var(--shadow-lg)] [&[hidden]]:hidden"
    >
      <div className="shrink-0 border-b border-divider/50 px-3 py-2 text-[11px] text-ink-subtle">
        <span className="line-clamp-2">{quote}</span>
      </div>
      {children}
    </div>,
    document.body,
  )
}

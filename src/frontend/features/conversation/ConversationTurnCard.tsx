/**
 * The one card of a conversation's turn, open or collapsed: the column's turns and the turn rail's scaled-down preview both render it.
 * Change a turn's look here, in `@gigachad/chat-ui`'s `turn.css` or in the caller's `renderBody`, never in the rail.
 */
"use client"

import { isValidElement, memo, useCallback, useState, type ReactNode } from "react"
import { motion, useReducedMotion } from "framer-motion"
import { TurnCard, TurnHeader } from "@gigachad/chat-ui"
import "@gigachad/chat-ui/turn.css"
import { ResizeEdges, type ResizeStart } from "@/components/ui/columnResize"

/** A collapsed turn renders its preview once it comes this close (px) to the viewport. */
const PREVIEW_MARGIN_PX = 400

/** Same element type, key and shallowly equal props: a re-created element of a memoized turn changes nothing. */
function sameNode(a: ReactNode, b: ReactNode): boolean {
  if (Object.is(a, b)) return true
  if (!isValidElement(a) || !isValidElement(b) || a.type !== b.type || a.key !== b.key) return false
  const left = a.props as Record<string, unknown>
  const right = b.props as Record<string, unknown>
  const keys = Object.keys(left)
  return keys.length === Object.keys(right).length && keys.every((key) => Object.is(left[key], right[key]))
}

/**
 * A collapsed turn's preview, rendered once it nears the viewport (or `wake` is set): a long history then parses only what is read.
 * Until then it reserves the preview's height cap and holds `text` for screen readers. A card in a hidden tab (no size) waits for its intersection.
 */
function LazyPreview({ wake, text, children }: { wake: boolean; text: string | undefined; children: ReactNode }) {
  const [near, setNear] = useState(false)
  const attach = useCallback((host: HTMLDivElement | null) => {
    if (!host) return
    // Already visible: fill before paint rather than flash the placeholder
    const rect = host.getBoundingClientRect()
    if (rect.width > 0 && rect.height > 0 && rect.bottom >= -PREVIEW_MARGIN_PX && rect.top <= window.innerHeight + PREVIEW_MARGIN_PX) {
      setNear(true)
      return
    }
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) setNear(true)
    }, { rootMargin: `${PREVIEW_MARGIN_PX}px` })
    observer.observe(host)
    return () => observer.disconnect()
  }, [])
  if (children == null) return null
  // Without an observer nothing would wake it
  if (near || wake || typeof IntersectionObserver === "undefined") return children
  return <div ref={attach} data-preview-pending style={{ height: "15vh" }}>{text && <span className="sr-only">{text}</span>}</div>
}

interface ConversationTurnCardProps {
  /** Marks the turn's place in the column, unset for a copy beside it (the rail's). */
  turnKey?: string
  label: string
  icon?: ReactNode
  open: boolean
  /** The live or last turn: never skipped off screen (see globals.css), so following the end always measures it. */
  atEnd?: boolean
  /** The turn is streaming right now: one that mounts live eases in, history does not. */
  live?: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  /** Opens and collapses at once, without easing in: for the find bar, which does not find text that is still transparent. */
  instant?: boolean
  /** The preview when collapsed, the card content when open. */
  content: ReactNode
  /** The collapsed preview's text for screen readers until it renders. */
  pendingText?: string
  onExpand?: () => void
  onResizeStart?: ResizeStart
}

/**
 * One turn's card; skipped while its props hold, so a streamed frame re-renders the live turn only.
 * Open or collapsed, it is the same card element: a toggled card on screen stays rendered, so the column measures its real size.
 */
export const ConversationTurnCard = memo(function ConversationTurnCard({ turnKey, label, icon, open, atEnd = false, live = false, focused = false, instant = false, content, pendingText, onExpand, onResizeStart }: ConversationTurnCardProps) {
  // Focus inside the card (its header by Tab) loads the preview, so the next Tab reaches it
  const [woken, setWoken] = useState(false)
  const [arrives] = useState(live)
  // The card's content eases in when the user toggles it, never when the turn first mounts
  const reduceMotion = useReducedMotion()
  const [shownOpen, setShownOpen] = useState(open)
  const [toggledByUser, setToggledByUser] = useState(false)
  if (shownOpen !== open) {
    setShownOpen(open)
    setToggledByUser(true)
  }
  return (
    <motion.div
      data-turn-key={turnKey}
      data-turn-end={atEnd || undefined}
      data-turn-arriving={(arrives && live) || undefined}
      onFocus={open ? undefined : () => setWoken(true)}
      initial={arrives && !reduceMotion ? { opacity: 0, y: 8 } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, ease: "easeOut" }}
    >
      <TurnCard expanded={open} focused={focused}>
        {/* On the card's own edges: the scroller's clip cuts off everything beside the cards */}
        <ResizeEdges onResizeStart={onResizeStart} />
        <motion.div
          key={open ? "open" : "closed"}
          initial={toggledByUser && !instant && !reduceMotion ? { opacity: 0, y: open ? 6 : -4 } : false}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, ease: "easeOut" }}
        >
          {open ? content : (
            <>
              <TurnHeader label={label} icon={icon} onExpand={() => onExpand?.()} />
              <LazyPreview wake={woken || focused} text={pendingText}>{content}</LazyPreview>
            </>
          )}
        </motion.div>
      </TurnCard>
    </motion.div>
  )
}, (prev, next) => prev.turnKey === next.turnKey && prev.label === next.label && prev.open === next.open && prev.atEnd === next.atEnd && prev.focused === next.focused && prev.instant === next.instant
  && prev.pendingText === next.pendingText && prev.onExpand === next.onExpand && prev.onResizeStart === next.onResizeStart && sameNode(prev.icon, next.icon) && sameNode(prev.content, next.content))

// Holds the inbox's order still while the pointer is over the list or the keyboard is in it, so that no row moves away from either.
import { useEffect, useRef, useState } from "react"
import type { InboxArrangement } from "@/features/threads/inboxGroups"

type HoldReason = "pointer" | "focus"
interface Hold {
  arrangement: InboxArrangement
  reasons: ReadonlySet<HoldReason>
}

/** `listProps(shown)` belong on the list, `shown` being the arrangement it shows; `held` is null while nothing holds it. */
export function useHeldArrangement() {
  const listRef = useRef<HTMLElement>(null)
  const [hold, setHold] = useState<Hold | null>(null)

  const letGo = (reason: HoldReason) => setHold((current) => {
    if (!current?.reasons.has(reason)) return current
    const reasons = new Set(current.reasons)
    reasons.delete(reason)
    return reasons.size > 0 ? { ...current, reasons } : null
  })
  const holdFor = (reason: HoldReason, shown: InboxArrangement) => setHold((current) => (
    { arrangement: current?.arrangement ?? shown, reasons: new Set([...current?.reasons ?? [], reason]) }
  ))

  // A row or list that leaves the page takes focus and pointer with it without an event
  useEffect(() => {
    if (!hold) return
    if (!listRef.current) return setHold(null)
    if (!listRef.current.contains(document.activeElement)) letGo("focus")
  })

  const listProps = (shown: InboxArrangement) => ({
    ref: listRef,
    onPointerEnter: () => holdFor("pointer", shown),
    onPointerLeave: () => letGo("pointer"),
    // A click leaves focus behind, which must not hold the list once the pointer left
    onFocus: (event: React.FocusEvent) => { if (event.target.matches(":focus-visible")) holdFor("focus", shown) },
    onBlur: (event: React.FocusEvent) => { if (!event.currentTarget.contains(event.relatedTarget)) letGo("focus") },
  })
  return { held: hold?.arrangement ?? null, listProps }
}

// The bar over a transcript's search hits: steps through them, also with Enter and Shift+Enter, and clears them, also with Escape.
"use client"

import { useMemo, type ReactNode, type RefObject } from "react"
import { ChevronDown, ChevronUp, X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useReadTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"

const FIELD_SELECTOR = "input, textarea, select, button, [contenteditable]:not([contenteditable='false'])"

/** Whether a key pressed in `target` steps the search: in the page body or the transcript, but in no field or button. */
function isSearchKeyTarget(target: EventTarget | null, transcript: HTMLElement | null): boolean {
  if (!(target instanceof Element)) return true
  const isInPlace = target === document.body || (transcript?.contains(target) ?? false)
  return isInPlace && !target.closest(FIELD_SELECTOR)
}

interface SearchHits {
  /** The shown hit, zero-based, null when none of the counted ones is shown. */
  index: number | null
  /** Undefined without a search: then there is no bar and no key is taken. */
  count: number | undefined
  onStep: (delta: 1 | -1) => void
  onClear: () => void
  transcriptRef: RefObject<HTMLElement | null>
}

/** The bar to put at the transcript's top edge, undefined without a search. */
export function useSearchHitsBar({ index, count, onStep, onClear, transcriptRef }: SearchHits): ReactNode {
  const readIsTabActive = useReadTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    if (!readIsTabActive() || !isOwnKeyTarget(event.target) || !isSearchKeyTarget(event.target, transcriptRef.current)) return
    if (event.key === "Escape") onClear()
    else if (event.key === "Enter") onStep(event.shiftKey ? -1 : 1)
    else return
    event.preventDefault()
  }, { active: count !== undefined })
  return useMemo(() => (count === undefined ? undefined : (
    // Inset past the cards' side margin: the column is clipped there under the top bar
    <div className="sticky top-2 z-10 flex h-0 justify-end pr-[calc(var(--gc-turn-side-margin)+0.75rem)]">
      <div role="group" aria-label="Search hits" className="flex h-7 items-center rounded-md bg-surface-elevated text-xs tabular-nums text-ink-muted">
        <span className="px-2">{index === null ? "–" : index + 1} / {count}</span>
        <IconButton icon={ChevronUp} label="Previous hit" onClick={() => onStep(-1)} />
        <IconButton icon={ChevronDown} label="Next hit" onClick={() => onStep(1)} />
        <IconButton icon={X} label="Clear search" onClick={onClear} />
      </div>
    </div>
  )), [index, count, onStep, onClear])
}

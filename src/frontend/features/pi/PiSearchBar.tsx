// The search hit bar at a thread transcript's top edge.
import { ChevronDown, ChevronUp, X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"

/** `index` is the shown hit, zero-based, null when none of the `count` hits is shown. */
export function SearchHitsBar({ index, count, onStep, onClear }: { index: number | null; count: number; onStep: (delta: 1 | -1) => void; onClear: () => void }) {
  return (
    <div className="sticky top-2 z-10 flex h-0 justify-end pr-3">
      <div role="group" aria-label="Search hits" className="flex h-7 items-center rounded-md bg-surface-elevated text-xs tabular-nums text-ink-muted">
        <span className="px-2">{index === null ? "–" : index + 1} / {count}</span>
        <IconButton icon={ChevronUp} label="Previous hit" onClick={() => onStep(-1)} />
        <IconButton icon={ChevronDown} label="Next hit" onClick={() => onStep(1)} />
        <IconButton icon={X} label="Clear search" onClick={onClear} />
      </div>
    </div>
  )
}

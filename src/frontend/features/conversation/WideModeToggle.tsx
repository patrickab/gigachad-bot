/** The wide mode toggle of a conversation, in the top bar's `wideToggle` slot; nothing without one. */
import { ChevronsLeftRight, ChevronsRightLeft } from "lucide-react"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"

export function WideModeToggle({ wide, onToggle }: { wide: boolean; onToggle: () => void }) {
  return (
    <InTopBar name="wideToggle">
      <button
        type="button"
        onClick={onToggle}
        aria-label={wide ? "Exit wide mode" : "Enter wide mode"}
        className="rounded-lg p-1.5 text-ink-subtle hidden-until-hover transition-opacity hover:text-ink hover:opacity-100 focus-visible:opacity-100"
      >
        {wide ? <ChevronsRightLeft className="h-4 w-4" /> : <ChevronsLeftRight className="h-4 w-4" />}
      </button>
    </InTopBar>
  )
}

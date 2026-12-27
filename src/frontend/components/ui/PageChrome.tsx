// The loading sign of a window with a list and pages below it (memory, scheduled tasks). The way back is in the window's header.
"use client"

import { Loader2 } from "lucide-react"

/** Centered loading indicator of a window's content. */
export function Spinner({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center py-16">
      <Loader2 className="h-4 w-4 animate-spin text-ink-muted" aria-label={label} />
    </div>
  )
}

// Centered loading sign for a window's content.
"use client"

import { Loader2 } from "lucide-react"

export function Spinner({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center py-16">
      <Loader2 className="h-4 w-4 animate-spin text-ink-muted" aria-label={label} />
    </div>
  )
}

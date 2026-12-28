// A form control with a small caption above it.
import type { ReactNode } from "react"

const FIELD_SHAPES = {
  /** For dialog forms. */
  regular: { wrapper: "flex flex-col gap-1", label: "text-[11px] text-ink-subtle" },
  /** For dense popover panels. */
  compact: { wrapper: "space-y-1", label: "text-[10px] text-ink-faint" },
} as const

export function Field({ label, children, compact = false }: { label: string; children: ReactNode; compact?: boolean }) {
  const shape = FIELD_SHAPES[compact ? "compact" : "regular"]
  return (
    <div className={shape.wrapper}>
      <span className={shape.label}>{label}</span>
      {children}
    </div>
  )
}

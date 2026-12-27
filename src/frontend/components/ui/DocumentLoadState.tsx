// What a view shows while its document loads (`LoadingPlaceholder`) and when that failed (`LoadFailure`).
import type { ReactNode } from "react"

/** `fill` fits a small embedded frame (full height, tiny text), the default pads a document view. */
type LoadStateSize = "panel" | "fill"

/** Load error with a Retry button. */
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize }) {
  const className = size === "fill"
    ? "flex h-full flex-col items-center justify-center gap-2 text-[10px] text-ink-faint"
    : "flex flex-col items-center justify-center gap-2 py-6 text-xs text-ink-faint"
  return (
    <div className={className}>
      <span role="alert">{message}</span>
      <button onClick={() => onRetry()} className="rounded px-2 py-1 text-ink-subtle hover:text-ink hover:bg-hover transition-colors">
        Retry
      </button>
    </div>
  )
}

/** Placeholder while a document loads; its data attribute tells the app shell's performance record that content is still missing. */
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize }) {
  return size === "fill"
    ? <div data-loading-placeholder className="flex h-full items-center justify-center text-[10px] text-ink-faint">Loading…</div>
    : <div data-loading-placeholder className="flex items-center justify-center py-6 text-xs text-ink-faint">Loading...</div>
}

/** Hairline bar filled to `percent`, in muted ink. */
export function Meter({ percent }: { percent: number }) {
  return <div className="h-0.5 overflow-hidden rounded-full bg-divider">
    <div className="h-full rounded-full bg-ink-faint" style={{ width: `${Math.min(100, percent)}%` }} />
  </div>
}

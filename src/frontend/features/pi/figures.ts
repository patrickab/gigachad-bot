// The figure formats of the Pi tab's factory views: durations, token counts and costs, an unknown (null or absent) number as the
// unknown mark (`formatKnown` of `@/lib/domain/factory`). They round differently from their namesakes there and in
// `features/factory/usage.ts`.
import { formatDuration as formatRunDuration } from "@/features/conversation/tools/format"
import { formatKnown, type MaybeKnown } from "@/lib/domain/factory"

/** Whole seconds below a minute, from there on as the tool rows write it. */
export function formatDuration(ms: MaybeKnown): string {
  return formatKnown(ms, (known) => {
    const seconds = Math.round(known / 1000)
    return seconds < 60 ? `${seconds}s` : formatRunDuration(known)
  })
}

export function formatTokens(count: MaybeKnown): string {
  return formatKnown(count, (known) => {
    if (known >= 1_000_000) return `${(known / 1_000_000).toFixed(1)}M`
    return known >= 1_000 ? `${(known / 1_000).toFixed(1)}k` : String(Math.round(known))
  })
}

export function formatCost(cost: MaybeKnown): string {
  return formatKnown(cost, (known) => `$${known < 0.01 ? known.toFixed(4) : known.toFixed(2)}`)
}

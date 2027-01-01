// Which sessions the user just stopped in this app: the thread list cannot tell a stopped run from a finished one.

/** How long after the stop a run's end still counts as caused by it. */
const STOP_SETTLES_WITHIN_MS = 10_000

const stoppedAtMs = new Map<string, number>()

export function noteOwnInterrupt(threadId: string): void {
  stoppedAtMs.set(threadId, Date.now())
}

export function isJustStoppedByUser(threadId: string): boolean {
  return Date.now() - (stoppedAtMs.get(threadId) ?? -Infinity) < STOP_SETTLES_WITHIN_MS
}

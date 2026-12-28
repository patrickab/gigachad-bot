// Which requests ran under an interaction's trace, and how long: from the browser's resource timing.

interface Interval { start: number; end: number }

const MAX_LOGGED = 1_000

const handedOut: { trace: string; at: number }[] = []
const fetches: (Interval & { url: string })[] = []
let observer: PerformanceObserver | null = null
let apiBase = () => ""

/** A new trace id, 16 hex digits as the backend's own. */
export function newTrace(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(8))
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("")
}

/** Milliseconds without the digits the browser's clock does not resolve. */
export function roundMs(ms: number): number {
  return Math.round(ms * 1_000) / 1_000
}

function log<Entry>(entries: Entry[], entry: Entry): void {
  if (entries.length === MAX_LOGGED) entries.shift()
  entries.push(entry)
}

function logFetches(entries: PerformanceEntryList): void {
  for (const entry of entries as PerformanceResourceTiming[]) {
    if (entry.initiatorType === "fetch") log(fetches, { url: entry.name, start: entry.startTime, end: entry.responseEnd })
  }
}

/** Follow the browser's timing of requests; those below `getApiBase()` count, which may change with the chosen server. */
export function observeRequests(getApiBase: () => string): void {
  apiBase = getApiBase
  // No `performance.getEntries`: that list ends after 250 entries, which one page load fills
  observer = new PerformanceObserver((list) => logFetches(list.getEntries()))
  observer.observe({ type: "resource", buffered: true })
}

/** Note that a request starting now carries `trace`. */
export function noteRequest(trace: string): void {
  log(handedOut, { trace, at: performance.now() })
}

function unionMs(intervals: Interval[]): number {
  let total = 0
  let coveredUntil = -Infinity
  for (const { start, end } of intervals.toSorted((a, b) => a.start - b.start)) {
    total += Math.max(0, end - Math.max(start, coveredUntil))
    coveredUntil = Math.max(coveredUntil, end)
  }
  return total
}

/**
 * The requests under `trace` begun before `paintedAt`, and the time at least one of them was under way until then.
 * `request_ms` is missing while the browser has not reported all of them.
 */
export function requestsBefore(paintedAt: number, trace: string): { requests: number; request_ms?: number } {
  const requests = handedOut.filter((request) => request.trace === trace && request.at <= paintedAt).length
  if (requests === 0) return { requests }
  logFetches(observer?.takeRecords() ?? [])
  const base = apiBase()
  const intervals = fetches
    .filter(({ url, start }) => url.startsWith(base) && start < paintedAt)
    // A timing does not name its trace: it is the one handed out last, right before the `fetch`
    .filter(({ start }) => handedOut.findLast(({ at }) => at <= start)?.trace === trace)
    .map(({ start, end }) => ({ start, end: Math.min(end, paintedAt) }))
  if (intervals.length < requests) return { requests }
  return { requests, request_ms: roundMs(unionMs(intervals)) }
}

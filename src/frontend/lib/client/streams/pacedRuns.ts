// Pacing of a repeated read that notices trigger, for the factory notice stream and the shared factory reads.
// - A run that starts no read (answers undefined) costs nothing, so it takes no rest

/** The least time between the end of a read and the next one a factory notice causes. */
export const NOTICE_REST_MS = 2_000

/** Asks for runs of one function, never two at a time and at least a rest apart. */
export interface PacedRuns {
  /** Run now, or once more after the run under way and its rest. Answers the run it started, undefined when it started none. */
  ask: () => Promise<void> | undefined
  /** Drop the run that waits, and start none any more. */
  stop: () => void
}

/** `run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait. */
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns {
  let isRunning = false
  let isAsked = false
  let isStopped = false
  let endedAtMs = -Infinity
  let waiting: ReturnType<typeof setTimeout> | undefined

  const finish = () => {
    isRunning = false
    endedAtMs = Date.now()
    if (isAsked) void ask()
  }
  const start = (): Promise<void> | undefined => {
    isAsked = false
    const running = run()
    if (running === undefined) return undefined
    isRunning = true
    return Promise.resolve(running).then(() => {}).finally(finish)
  }
  const ask = (): Promise<void> | undefined => {
    if (isStopped) return undefined
    if (isRunning) {
      isAsked = true
      return undefined
    }
    clearTimeout(waiting)
    const waitMs = endedAtMs + restMs() - Date.now()
    if (waitMs <= 0) return start()
    waiting = setTimeout(() => { void start() }, waitMs)
    return undefined
  }
  const stop = () => {
    isStopped = true
    clearTimeout(waiting)
  }
  return { ask, stop }
}

// Paces a read that notices trigger: runs never overlap and rest in between.

/** The rest between two reads of factory state: each takes seconds and starts a process on the host. */
export const NOTICE_REST_MS = 2_000

export interface PacedRuns {
  /** Run now, or once more after the run under way and its rest. Answers the run it started, undefined when it started none. */
  ask: () => Promise<void> | undefined
  /** `ask` without the rest: for a change that nothing announced. */
  askAtOnce: () => Promise<void> | undefined
  /** Drop the run that waits, and start none any more. */
  stop: () => void
}

/** `run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and takes no rest. */
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns {
  let isRunning = false
  let isAsked = false
  let isStopped = false
  let isRestSkipped = false
  let endedAtMs = -Infinity
  let waiting: ReturnType<typeof setTimeout> | undefined

  const finish = () => {
    isRunning = false
    endedAtMs = Date.now()
    if (isAsked) void ask()
  }
  const start = (): Promise<void> | undefined => {
    isAsked = false
    isRestSkipped = false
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
    const waitMs = isRestSkipped ? 0 : endedAtMs + restMs() - Date.now()
    if (waitMs <= 0) return start()
    waiting = setTimeout(() => { void start() }, waitMs)
    return undefined
  }
  const askAtOnce = () => {
    isRestSkipped = true
    return ask()
  }
  const stop = () => {
    isStopped = true
    clearTimeout(waiting)
  }
  return { ask, askAtOnce, stop }
}

// Runs a read, build or other repeatable job one at a time: calls during a run share the one run that follows it.

/** `read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it. */
export function readOneAtATime<T>(read: () => Promise<T>): () => Promise<T> {
  let running: Promise<T> | null = null
  let following: Promise<T> | null = null
  const start = () => {
    following = null
    running = read().finally(() => { running = null })
    return running
  }
  return () => {
    // Asked first: a read that just ended may not have started its follower yet
    if (following) return following
    if (!running) return start()
    following = running.then(start, start)
    return following
  }
}

// Runs builds, or other repeatable jobs, one at a time.

/**
 * The returned trigger resolves once a build that started after the call has finished.
 * Triggers during a build ask for one more build, however many arrive; `build` must not throw.
 */
export function createBuildQueue(build: () => Promise<void>): () => Promise<void> {
  let running: Promise<void> | null = null
  let followUp = false
  const drain = async () => {
    try {
      do {
        followUp = false
        await build()
      } while (followUp)
    } finally {
      running = null
    }
  }
  return () => {
    if (running) {
      followUp = true
      return running
    }
    running = drain()
    return running
  }
}

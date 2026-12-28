// Retries a lazy import: a chunk request can fail while the dev server recompiles or a deploy swaps chunks.

const ATTEMPTS = 5
const FIRST_DELAY_MS = 300

/** Calls `load` with backoff up to `ATTEMPTS` times, then rejects with the last error. */
export async function retryImport<T>(load: () => Promise<T>): Promise<T> {
  // Turbopack forgets a failed chunk, so calling `load` again refetches it
  for (let attempt = 1, delay = FIRST_DELAY_MS; ; attempt += 1, delay *= 2) {
    try {
      return await load()
    } catch (error) {
      if (attempt >= ATTEMPTS) throw error
    }
    await new Promise((resolve) => setTimeout(resolve, delay))
  }
}

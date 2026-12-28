// Backend values shared by every view: each resource is read once for all its callers, and again on demand.

/** One backend value shared by every subscriber. */
export interface Resource<T> {
  /** Latest value, undefined until the first load resolved. */
  get: () => T | undefined
  subscribe: (listener: () => void) => () => void
  /** Read from the backend. Concurrent callers share one request, which one caller's abort never cancels for the others. */
  load: (signal?: AbortSignal) => Promise<T>
  /**
   * Announce that the value changed: a subscribed one is read again, an unsubscribed one forgotten, one never loaded stays unread.
   * A read in progress is repeated and its callers get the later answer. A re-read that fails is retried by `revalidateStale`.
   */
  invalidate: () => void
  /** Read again, also a value never loaded. A read in progress is left alone, unless it hangs and is replaced. */
  reread: () => void
  /** Store `value`, e.g. a mutation's response. Only an answer read after it replaces it. */
  set: (value: T) => void
}

/** One read in progress, shared by every `load` caller that joined it. */
interface Flight<T> {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (cause: unknown) => void
  controller: AbortController
  /** The current request began in this task, so it already sees every change announced so far. */
  fresh: boolean
  /** A change was announced after the current request began: its answer is dropped and the request sent again. */
  stale: boolean
  sentAtMs: number
  waitingCallerCount: number
  /** Runs to its end however many callers leave. */
  held: boolean
}

const resets = new Set<() => void>()
/** What `revalidateStale` runs. */
const staleRetries = new Set<() => void>()
const ignore = () => {}
/** How long a request may go unanswered before it counts as hanging on a dead connection. */
export const HUNG_REQUEST_MS = 15_000

export interface ResourceOptions<T> {
  /** Whether an answer equals the held value, which then stays the same object and notifies nobody. */
  same?: (current: T, next: T) => boolean
}

/** Share `read`'s result between every caller and subscriber. */
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T> {
  let value: T | undefined
  let flight: Flight<T> | null = null
  const listeners = new Set<() => void>()

  /** Send `current`'s request, once more for as long as a change outdates its answer. */
  const request = (current: Flight<T>) => {
    const { controller } = current
    current.fresh = true
    current.stale = false
    current.sentAtMs = Date.now()
    queueMicrotask(() => { current.fresh = false })
    /** Whether this answer settles `current`; a stale one sends the request again instead. */
    const settles = () => {
      if (flight !== current || current.controller !== controller) return false
      if (!current.stale) return true
      request(current)
      return false
    }
    read(controller.signal).then(
      (result) => {
        if (!settles()) return
        flight = null
        staleRetries.delete(retry)
        if (value !== undefined && options?.same?.(value, result)) {
          current.resolve(value)
          return
        }
        value = result
        listeners.forEach((listener) => listener())
        current.resolve(result)
      },
      (cause: unknown) => {
        if (!settles()) return
        flight = null
        current.reject(cause)
      },
    )
  }

  const begin = (): Flight<T> => {
    const { promise, resolve, reject } = Promise.withResolvers<T>()
    // Callers observe a promise of their own, so a read all of them left would reject unhandled
    promise.catch(ignore)
    const current: Flight<T> = {
      promise, resolve, reject, controller: new AbortController(), fresh: false, stale: false, sentAtMs: 0, waitingCallerCount: 0, held: false,
    }
    flight = current
    request(current)
    return current
  }

  const isHung = (current: Flight<T>) => Date.now() - current.sentAtMs >= HUNG_REQUEST_MS

  const replaceRequest = (current: Flight<T>) => {
    current.controller.abort()
    current.controller = new AbortController()
    request(current)
  }

  /** Outdate `current`'s request, unless it already sees the change. */
  const restart = (current: Flight<T>) => {
    if (current.fresh) return
    if (isHung(current)) return replaceRequest(current)
    // Not aborted: the backend finishes aborted list reads too, so each change of a burst would cost it a read
    current.stale = true
  }

  const load = (signal?: AbortSignal): Promise<T> => {
    if (signal?.aborted) return Promise.reject(signal.reason)
    const current = flight ?? begin()
    current.waitingCallerCount += 1
    const { promise, resolve, reject } = Promise.withResolvers<T>()
    const leave = () => {
      reject(signal?.reason)
      current.waitingCallerCount -= 1
      if (current.waitingCallerCount > 0 || current.held) return
      current.controller.abort()
      if (flight === current) flight = null
    }
    signal?.addEventListener("abort", leave, { once: true })
    void current.promise.then(resolve, reject).finally(() => signal?.removeEventListener("abort", leave))
    return promise
  }

  const invalidate = () => {
    if (flight) restart(flight)
    if (listeners.size === 0) {
      value = undefined
      staleRetries.delete(retry)
      return
    }
    if (value === undefined) return
    const current = flight ?? begin()
    current.held = true
    staleRetries.add(retry)
  }

  const reread = () => {
    const current = flight ?? begin()
    current.held = true
    if (isHung(current)) replaceRequest(current)
  }

  function retry() {
    if (!flight) invalidate()
  }

  resets.add(() => {
    flight = null
    value = undefined
  })

  return {
    get: () => value,
    subscribe: (listener) => {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    load,
    invalidate,
    reread,
    set: (next) => {
      value = next
      if (flight) restart(flight)
      listeners.forEach((listener) => listener())
    },
  }
}

/** One resource per key, created on first use. */
export interface ResourceFamily<T> {
  (key: string): Resource<T>
  /** Every resource created so far. */
  members: () => Resource<T>[]
}

/** Share `read`'s result per key, e.g. the reasoning levels of each model. */
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T> {
  const members = new Map<string, Resource<T>>()
  const member = (key: string) => {
    let found = members.get(key)
    if (!found) {
      found = createResource((signal) => read(key, signal), options)
      members.set(key, found)
    }
    return found
  }
  return Object.assign(member, { members: () => [...members.values()] })
}

/** Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing. */
export async function refresh<T>(resource: Resource<T>): Promise<void> {
  resource.invalidate()
  // Only a subscribed value survives `invalidate`, which already reads it
  if (resource.get() !== undefined) await resource.load().catch(ignore)
}

/** Read every resource again whose latest re-read failed, and run what `retryWhenStale` holds. */
export function revalidateStale(): void {
  [...staleRetries].forEach((retry) => retry())
}

/** Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. */
export function retryWhenStale(read: () => void, signal: AbortSignal): void {
  if (signal.aborted) return
  const once = () => { staleRetries.delete(once); read() }
  staleRetries.add(once)
  signal.addEventListener("abort", () => staleRetries.delete(once), { once: true })
}

/** Run `forget` with every `resetResources`, for state kept beside a resource. */
export function onResourcesReset(forget: () => void): void {
  resets.add(forget)
}

/** Forget every value and read in progress without notifying, so one test's values never reach the next. */
export function resetResources(): void {
  staleRetries.clear()
  resets.forEach((reset) => reset())
}

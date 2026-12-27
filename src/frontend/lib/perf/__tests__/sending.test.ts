// When the buffered records leave the page and what a failed sending does, seen in `fetch`.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { PageRecord } from "@/lib/client"

const SEND_INTERVAL_MS = 30_000
const MAX_BATCH_RECORDS = 200
const MAX_BUFFERED_RECORDS = 1_000

let perf: typeof import("@/lib/perf")
let addPageRecord: typeof import("@/lib/perf/records").addPageRecord
let fetchMock: ReturnType<typeof vi.fn<typeof fetch>>
let idleCallbacks: (() => void)[]

/** The data layer calls `fetch` a few promises later. */
const requestsStarted = () => vi.advanceTimersByTimeAsync(0)

async function becomeIdle() {
  idleCallbacks.splice(0).forEach((callback) => callback())
  await requestsStarted()
}

async function hidePage() {
  vi.spyOn(document, "hidden", "get").mockReturnValue(true)
  document.dispatchEvent(new Event("visibilitychange"))
  await requestsStarted()
}

function addRecords(count: number) {
  for (let index = 0; index < count; index++) addPageRecord({ area: "browser.socket", name: "event", count: index })
}

function sendings() {
  return fetchMock.mock.calls.map(([url, init]) => {
    const { is_agent, records } = JSON.parse(String(init!.body)) as { is_agent: boolean; records: PageRecord[] }
    return { url: String(url), keepalive: init!.keepalive ?? false, isAgent: is_agent, records }
  })
}

beforeEach(async () => {
  idleCallbacks = []
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance", "requestAnimationFrame"] })
  vi.stubGlobal("requestIdleCallback", (callback: () => void) => idleCallbacks.push(callback))
  // Bodies stay readable here, also of a full batch
  vi.stubGlobal("CompressionStream", undefined)
  fetchMock = vi.fn<typeof fetch>(async () => new Response(null, { status: 204 }))
  vi.stubGlobal("fetch", fetchMock)
  vi.resetModules()
  const client = await import("@/lib/client")
  client.configureClient((await import("@/lib/clientSetup")).browserClientPlatform)
  perf = await import("@/lib/perf")
  ;({ addPageRecord } = await import("@/lib/perf/records"))
  perf.startPageRecording()
  perf.cancelInteraction("app_load")
})

afterEach(async () => {
  await hidePage()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it("sends only once the page is idle and no interaction runs", async () => {
  addRecords(2)
  perf.startInteraction("open_chat")
  await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
  await becomeIdle()
  expect(sendings()).toEqual([])

  perf.cancelInteraction("open_chat")
  await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
  expect(sendings()).toEqual([])
  await becomeIdle()

  expect(sendings()).toMatchObject([{ keepalive: false, isAgent: false, records: [{ age_ms: 2 * SEND_INTERVAL_MS }, { count: 1 }] }])
  expect(sendings()[0].url).toMatch(/\/api\/perf\/records$/)
})

it("sends nothing while there is nothing to send", async () => {
  await vi.advanceTimersByTimeAsync(3 * SEND_INTERVAL_MS)
  await becomeIdle()
  await hidePage()
  expect(sendings()).toEqual([])
})

it("splits what waits into batches the backend takes", async () => {
  addRecords(2 * MAX_BATCH_RECORDS + 1)
  await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
  await becomeIdle()
  expect(sendings().map(({ records }) => records.length)).toEqual([MAX_BATCH_RECORDS, MAX_BATCH_RECORDS, 1])
})

it("sends at once when the page gets hidden, in a request that outlives it, uncompressed", async () => {
  vi.stubGlobal("CompressionStream", class {})
  addRecords(MAX_BATCH_RECORDS)
  perf.startInteraction("open_chat")
  await hidePage()
  expect(sendings()).toMatchObject([{ keepalive: true, records: { length: MAX_BATCH_RECORDS } }])
})

it("keeps the request of an ending page within what the browser keeps alive", async () => {
  const longName = "x".repeat(80)
  for (let index = 0; index < MAX_BATCH_RECORDS; index++) {
    addPageRecord({ area: "browser.long_frame", name: "session", detail: { script: longName, function: longName, invoker: longName } })
  }
  await hidePage()

  const [kept, ...further] = sendings()
  expect(String(fetchMock.mock.calls[0][1]!.body).length).toBeLessThanOrEqual(64 * 1024)
  expect([kept, ...further].map(({ keepalive }) => keepalive)).toEqual([true, false])
  expect(kept.records.length + further[0].records.length).toBe(MAX_BATCH_RECORDS)
})

it("says that an agent's browser measured", async () => {
  vi.spyOn(navigator, "userAgent", "get").mockReturnValue("Mozilla/5.0 HeadlessChrome/140.0")
  addRecords(1)
  await hidePage()
  expect(sendings()).toMatchObject([{ isAgent: true }])
})

it("drops what a failed sending held, and the oldest records of a full buffer", async () => {
  fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"))
  addRecords(1)
  await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
  await becomeIdle()
  await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
  await becomeIdle()
  expect(fetchMock).toHaveBeenCalledTimes(1)

  fetchMock.mockClear()
  addRecords(MAX_BUFFERED_RECORDS + 5)
  await hidePage()
  const counts = sendings().flatMap(({ records }) => records.map(({ count }) => count))
  expect(counts).toHaveLength(MAX_BUFFERED_RECORDS)
  expect(counts[0]).toBe(5)
})

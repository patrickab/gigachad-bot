import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { PageRecord } from "@/lib/client"

type Perf = typeof import("@/lib/perf")

const FRAME_MS = 16
const PAST_SEND_INTERVAL_MS = 31_000

let perf: Perf
let client: typeof import("@/lib/client")
let fetchMock: ReturnType<typeof vi.fn<typeof fetch>>
let resourceTimings: Partial<PerformanceResourceTiming>[]
/** How far the clock runs ahead of the timers: time the main thread spent busy. */
let busyMs: number

class FakePerformanceObserver {
  observe() {}
  takeRecords() { return resourceTimings.splice(0) }
}

/** A trusted key press, which jsdom cannot send, handled by `handle` after `delayMs` of a busy main thread. */
function pressKey(handle: () => void, delayMs = 0) {
  const event = { type: "keydown", isTrusted: true, timeStamp: performance.now() } as KeyboardEvent
  busyMs += delayMs
  for (const [type, listener] of vi.mocked(window.addEventListener).mock.calls) {
    if (type === "keydown") (listener as EventListener)(event)
  }
  handle()
}

function setHidden(isHidden: boolean) {
  vi.spyOn(document, "hidden", "get").mockReturnValue(isHidden)
  document.dispatchEvent(new Event("visibilitychange"))
}

async function sentRecords(): Promise<PageRecord[]> {
  await vi.advanceTimersByTimeAsync(PAST_SEND_INTERVAL_MS)
  setHidden(true)
  const bodies = fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/perf/records")).map(([, init]) => JSON.parse(String(init!.body)))
  return bodies.flatMap((body: { records: PageRecord[] }) => body.records)
}

async function requestMarks() {
  await client.fetchBackendConfig()
  const headers = new Headers(fetchMock.mock.lastCall![1]!.headers)
  return { trace: headers.get("X-Trace-Id"), page: headers.get("X-Page") }
}

const paint = () => vi.advanceTimersByTimeAsync(2 * FRAME_MS)

/** Recording on, with the `app_load` of the page over. */
async function startRecording() {
  perf.startPageRecording()
  perf.cancelInteraction("app_load")
  await vi.advanceTimersByTimeAsync(5_000)
}

beforeEach(async () => {
  busyMs = 0
  resourceTimings = []
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance", "Date", "requestAnimationFrame", "cancelAnimationFrame"] })
  const now = performance.now.bind(performance)
  vi.spyOn(performance, "now").mockImplementation(() => now() + busyMs)
  vi.spyOn(window, "addEventListener")
  vi.stubGlobal("PerformanceObserver", FakePerformanceObserver)
  fetchMock = vi.fn<typeof fetch>(async () => new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } }))
  vi.stubGlobal("fetch", fetchMock)
  vi.resetModules()
  client = await import("@/lib/client")
  client.configureClient((await import("@/lib/clientSetup")).browserClientPlatform)
  perf = await import("@/lib/perf")
})

afterEach(() => {
  setHidden(true)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it("records each step once, from the time of the input event to after the paint", async () => {
  await startRecording()
  perf.showSurface("session", 4)
  pressKey(() => perf.startInteraction("open_session", { key: "one" }), 40)
  await vi.advanceTimersByTimeAsync(200)
  perf.interactionPainted("open_session", "first", { key: "one", count: 12 })
  perf.interactionPainted("open_session", "first", { key: "one", count: 12 })
  await vi.advanceTimersByTimeAsync(300)
  perf.interactionPainted("open_session", "complete", { key: "one", count: 120 })
  await paint()
  perf.interactionPainted("open_session", "first")
  await paint()

  const records = await sentRecords()

  expect(records.map(({ name }) => name)).toEqual(["open_session.first", "open_session.complete"])
  const [first, complete] = records
  expect(first.ms).toBeGreaterThan(240)
  expect(first.ms).toBeLessThanOrEqual(240 + 2 * FRAME_MS)
  expect(complete.ms).toBeGreaterThan(540)
  expect(first).toMatchObject({ area: "browser.interaction", detail: { surface: "session", device: "desktop", size: "10-99", requests: 0 } })
  expect(complete).toMatchObject({ trace: first.trace, detail: { size: "100-999" } })
})

it("starts the load of the page with the navigation", async () => {
  await vi.advanceTimersByTimeAsync(700)
  perf.startPageRecording()
  perf.interactionPainted("app_load", "ready")
  await paint()
  const [record] = await sentRecords()
  expect(record.name).toBe("app_load.ready")
  expect(record.ms).toBeGreaterThan(700)
})

it.each<{ case: string; act: () => void | Promise<unknown> }>([
  { case: "another key", act: () => perf.interactionPainted("open_chat", "complete", { key: "other" }) },
  { case: "a page hidden before the step", act: () => { setHidden(true); setHidden(false); perf.interactionPainted("open_chat", "complete") } },
  { case: "a page hidden before the paint", act: () => { perf.interactionPainted("open_chat", "complete"); setHidden(true); setHidden(false) } },
  { case: "a cancel", act: () => { perf.cancelInteraction("open_chat"); perf.interactionPainted("open_chat", "complete") } },
  { case: "the time limit", act: () => vi.advanceTimersByTimeAsync(60_001).then(() => perf.interactionPainted("open_chat", "complete")) },
])("records nothing after $case", async ({ act }) => {
  await startRecording()
  perf.startInteraction("open_chat", { key: "one" })
  await act()
  await paint()
  expect(await sentRecords()).toEqual([])
})

it("ends an interaction with the steps already marked, and records none marked later", async () => {
  await startRecording()
  perf.startInteraction("open_chat")
  perf.interactionPainted("open_chat", "first")
  perf.endInteraction("open_chat")
  perf.interactionPainted("open_chat", "complete")
  await paint()
  perf.interactionPainted("open_chat", "complete")
  await paint()
  expect((await sentRecords()).map(({ name }) => name)).toEqual(["open_chat.first"])
})

it("keeps waiting for the first output of a message longer than for any other step", async () => {
  await startRecording()
  perf.startInteraction("send")
  await vi.advanceTimersByTimeAsync(5 * 60_000)
  perf.interactionPainted("send", "first_output")
  await paint()
  expect((await sentRecords()).map(({ name }) => name)).toEqual(["send.first_output"])
})

it("marks the requests of a running interaction with its trace, all others as background with a trace of their own", async () => {
  await startRecording()
  const before = [await requestMarks(), await requestMarks()]
  perf.showSurface("chat", 3)
  perf.startInteraction("open_chat")
  const during = [await requestMarks(), await requestMarks()]
  perf.interactionPainted("open_chat", "complete")
  await paint()
  const after = await requestMarks()

  const [record] = await sentRecords()

  expect(during).toEqual([0, 1].map(() => ({ trace: record.trace, page: "user;desktop;chat;1-9" })))
  expect(before.map(({ page }) => page)).toEqual(["background;desktop;other;-", "background;desktop;other;-"])
  expect(after.page).toBe("background;desktop;chat;1-9")
  expect(new Set([...before, during[0], after].map(({ trace }) => trace)).size).toBe(4)
  expect(record.detail).toMatchObject({ requests: 2 })
})

it("marks a request within a second of a key press as caused by the user", async () => {
  await startRecording()
  pressKey(() => {})
  await vi.advanceTimersByTimeAsync(900)
  expect((await requestMarks()).page).toMatch(/^user;/)
  await vi.advanceTimersByTimeAsync(200)
  expect((await requestMarks()).page).toMatch(/^background;/)
})

it("gives the creation of a session the trace of `new_session` and the message after it that of `send`", async () => {
  await startRecording()
  perf.startInteraction("send")
  perf.startInteraction("new_session")
  perf.interactionPainted("send", "own_message")
  const creation = await requestMarks()
  perf.interactionPainted("new_session", "ready")
  await paint()
  const message = await requestMarks()
  const later = await requestMarks()
  perf.interactionPainted("send", "first_output")
  await paint()

  const traces = new Map((await sentRecords()).map(({ name, trace }) => [name, trace]))

  expect(creation.trace).toBe(traces.get("new_session.ready"))
  expect(message.trace).toBe(traces.get("send.first_output"))
  expect(later).toMatchObject({ page: "background;desktop;other;-" })
})

it("marks the message of a new session with the trace of `send` once it is handed out, before the session is ready", async () => {
  await startRecording()
  perf.startInteraction("send")
  perf.startInteraction("new_session")
  const creation = await requestMarks()
  perf.handOutTrace("send")
  const message = await requestMarks()
  perf.interactionPainted("new_session", "ready")
  perf.interactionPainted("send", "first_output")
  await paint()

  const traces = new Map((await sentRecords()).map(({ name, trace }) => [name, trace]))

  expect(creation.trace).toBe(traces.get("new_session.ready"))
  expect(message.trace).toBe(traces.get("send.first_output"))
})

it("gives a message sent before the paint of its new session the trace of `send`", async () => {
  await startRecording()
  perf.startInteraction("send")
  perf.startInteraction("new_session")
  perf.interactionPainted("new_session", "ready")
  const message = await requestMarks()
  await paint()
  perf.interactionPainted("send", "first_output")
  await paint()

  const traces = new Map((await sentRecords()).map(({ name, trace }) => [name, trace]))

  expect(message.trace).toBe(traces.get("send.first_output"))
})

it("measures how long requests were under way until the paint: overlaps once, other traffic not", async () => {
  await startRecording()
  const start = performance.now()
  const request = (path: string, from: number, to: number) => ({
    initiatorType: "fetch", name: `${client.getApiBase()}${path}`, startTime: start + from, responseEnd: start + to,
  })
  perf.startInteraction("open_file")
  await requestMarks()
  await vi.advanceTimersByTimeAsync(10)
  await requestMarks()
  await vi.advanceTimersByTimeAsync(90)
  perf.interactionPainted("open_file", "shown")
  await paint()
  await requestMarks()
  resourceTimings.push(
    request("/config", 0, 40), request("/config", 10, 60), request("/config", 200, 260),
    { ...request("/logo", 0, 90), initiatorType: "img" },
  )
  const [record] = await sentRecords()
  expect(record.detail).toMatchObject({ requests: 2, request_ms: 60 })
})

it("shows a panel beside a session as the surface in front, else what was shown last", async () => {
  await startRecording()
  const hideDiff = perf.showSurface("diff")
  const hideSession = perf.showSurface("session")
  const surface = async () => (await requestMarks()).page!.split(";")[2]
  expect(await surface()).toBe("diff")
  hideDiff()
  expect(await surface()).toBe("session")
  hideSession()
  expect(await surface()).toBe("other")
})

it("records nothing and marks no request without `startPageRecording`", async () => {
  perf.startInteraction("open_chat")
  perf.interactionPainted("open_chat", "complete")
  await paint()
  expect(await requestMarks()).toEqual({ trace: null, page: null })
  expect(await sentRecords()).toEqual([])
})

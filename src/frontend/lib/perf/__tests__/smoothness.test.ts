import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { PageRecord } from "@/lib/client"

const MINUTE_MS = 60_000
const SCROLL_SETTLE_MS = 100

let perf: typeof import("@/lib/perf")
let takeRecords: () => PageRecord[]
let clockMs: number
let frameCallbacks: FrameRequestCallback[]
let observers: Map<string, (entries: object[]) => void>

class FakePerformanceObserver {
  static supportedEntryTypes = ["resource", "event", "long-animation-frame"]
  constructor(private callback: (list: { getEntries: () => object[] }) => void) {}
  observe({ type }: { type: string }) {
    observers.set(type, (entries) => this.callback({ getEntries: () => entries }))
  }
  takeRecords() { return [] }
}

/** The display draws a frame `intervalMs` after the last one. */
function drawFrame(intervalMs: number) {
  clockMs += intervalMs
  frameCallbacks.splice(0).forEach((callback) => callback(clockMs))
}

function recordsOf(area: string) {
  vi.advanceTimersByTime(MINUTE_MS)
  return takeRecords().filter((record) => record.area === area)
}

function longFrame(durationMs: number, scripts: object[] = []) {
  return { startTime: 0, duration: durationMs, blockingDuration: durationMs - 50, scripts }
}

const script = (sourceURL: string, duration = 40) => ({
  sourceURL, duration, sourceFunctionName: "renderRows", invokerType: "event-listener",
})

async function startRecording() {
  perf = await import("@/lib/perf")
  ;({ takeRecords } = await import("@/lib/perf/records"))
  perf.startPageRecording()
  perf.cancelInteraction("app_load")
}

beforeEach(() => {
  clockMs = 1_000
  frameCallbacks = []
  observers = new Map()
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
  // Idle never comes: nothing is sent, the records wait to be taken
  vi.stubGlobal("requestIdleCallback", () => 0)
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => frameCallbacks.push(callback))
  vi.stubGlobal("PerformanceObserver", FakePerformanceObserver)
  vi.spyOn(performance, "now").mockImplementation(() => clockMs)
  vi.resetModules()
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it.each([
  { hertz: 60, stallMs: 100, dropped: 5 },
  { hertz: 120, stallMs: 100, dropped: 11 },
  // Browsers that round their frame times to whole milliseconds
  { hertz: 60, stallMs: 100, dropped: 5, round: Math.round },
  { hertz: 120, stallMs: 0, dropped: 0, round: Math.round },
])("counts $dropped dropped frames at $hertz Hz with a stall of $stallMs ms", async ({ hertz, stallMs, dropped, round = (ms: number) => ms }) => {
  await startRecording()
  perf.setStreaming(true)
  const frameMs = 1_000 / hertz
  drawFrame(frameMs)
  for (let frame = 0; frame < 20; frame++) drawFrame(round((frame + 1) * frameMs) - round(frame * frameMs))
  if (stallMs > 0) drawFrame(stallMs)
  perf.setStreaming(false)
  drawFrame(frameMs)

  expect(recordsOf("browser.frames")).toMatchObject([{ name: "stream", detail: { frames: stallMs > 0 ? 22 : 21, dropped } }])
  expect(frameCallbacks).toEqual([])
})

it("counts the frames of any scroller until it rests", async () => {
  const scroller = document.body.appendChild(document.createElement("div"))
  await startRecording()
  expect(frameCallbacks).toEqual([])
  scroller.dispatchEvent(new Event("scroll"))
  drawFrame(10)
  drawFrame(10)
  drawFrame(SCROLL_SETTLE_MS)
  scroller.remove()

  expect(frameCallbacks).toEqual([])
  expect(recordsOf("browser.frames")).toMatchObject([{ name: "scroll", ms: 110, detail: { frames: 2 } }])
})

it("does not count the time a streaming page is hidden", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })))
  await startRecording()
  perf.setStreaming(true)
  drawFrame(10)
  drawFrame(10)
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true)
  document.dispatchEvent(new Event("visibilitychange"))
  hidden.mockReturnValue(false)
  drawFrame(MINUTE_MS)
  drawFrame(10)

  expect(recordsOf("browser.frames")).toMatchObject([{ ms: 10, detail: { frames: 1, dropped: 0 } }])
})

it.each([
  { source: "an own script", url: `${window.location.origin}/_next/static/chunks/app-1a2b.js?v=1`, named: { script: "app-1a2b.js", function: "renderRows" } },
  { source: "an own script with an odd name", url: `${window.location.origin}/_next/static/chunks/%5Bid%5D.js`, named: { function: "renderRows" } },
  { source: "a file of the user", url: `${window.location.origin}/api/files/secret.js`, named: { script: "other" } },
  { source: "a foreign script", url: "https://example.com/_next/tracker.js", named: { script: "other" } },
  { source: "code without a file", url: "", named: { script: "other" } },
])("names the longest script of a long frame: $source", async ({ url, named }) => {
  await startRecording()
  observers.get("long-animation-frame")!([longFrame(90, [script(`${window.location.origin}/_next/short.js`, 10), script(url)])])

  const [record] = recordsOf("browser.long_frame")
  expect(record).toMatchObject({ name: "other", ms: 90 })
  expect(record.detail).toEqual({ surface: "other", device: "desktop", blocking_ms: 40, invoker: "event-listener", ...named })
})

it("keeps the longest frames of a busy minute", async () => {
  await startRecording()
  observers.get("long-animation-frame")!(Array.from({ length: 100 }, (_, index) => longFrame(50 + index)))

  const lengths = recordsOf("browser.long_frame").map(({ ms }) => ms!)
  expect(lengths).toHaveLength(20)
  expect(Math.min(...lengths)).toBe(130)
})

it("leaves out the frames the page slept through", async () => {
  await startRecording()
  const frame = (duration: number, blockingDuration: number) => ({ ...longFrame(duration), blockingDuration })
  observers.get("long-animation-frame")!([frame(MINUTE_MS, 0), frame(30_000, 28), frame(1_500, 1_450), frame(60, 0)])

  expect(recordsOf("browser.long_frame")).toMatchObject([
    { ms: 1_500, detail: { blocking_ms: 1_450 } },
    { ms: 60, detail: { blocking_ms: 0 } },
  ])
})

it("records a slow input once, not the events that repeat it", async () => {
  await startRecording()
  const press = { startTime: 100, duration: 160, processingStart: 130, processingEnd: 210 }
  observers.get("event")!([{ ...press, name: "keydown" }, { ...press, name: "keypress" }])

  expect(recordsOf("browser.slow_input")).toMatchObject([{ name: "keydown", ms: 160, detail: { input_delay_ms: 30, processing_ms: 80 } }])
})

it("samples memory without a heap size the browser does not tell", async () => {
  vi.stubGlobal("requestIdleCallback", undefined)
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })))
  await startRecording()
  clockMs = 10 * MINUTE_MS
  vi.advanceTimersByTime(10 * MINUTE_MS)

  const [record] = takeRecords()
  expect(record).toMatchObject({ area: "browser.memory", name: "page", detail: { page_age_minutes: 10, dom_nodes: expect.any(Number) } })
  expect(record).not.toHaveProperty("bytes")
})

it("records nothing and throws nothing without the browser's observers", async () => {
  vi.stubGlobal("PerformanceObserver", undefined)
  const { turnRecordingOn } = await import("@/lib/perf/recording")
  const { startSmoothnessRecording } = await import("@/lib/perf/smoothness")
  ;({ takeRecords } = await import("@/lib/perf/records"))
  turnRecordingOn()
  startSmoothnessRecording()
  vi.advanceTimersByTime(MINUTE_MS)

  expect(takeRecords()).toEqual([])
})

// What the records say about the messages the data layer received.
import { afterEach, beforeEach, expect, it, vi } from "vitest"

const WINDOW_MS = 60_000

let countStreamMessage: typeof import("@/lib/perf/streamMessages").countStreamMessage
let takeRecords: typeof import("@/lib/perf/records").takeRecords
let interactions: typeof import("@/lib/perf/interactions")

/** What each `browser.socket` record says, without the time and the view it was taken in. */
function socketRecords() {
  return takeRecords()
    .filter(({ area }) => area === "browser.socket")
    .map(({ name, count, bytes, detail }) => ({ name, cause: detail?.cause, count, bytes }))
}

beforeEach(async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance", "requestAnimationFrame"] })
  vi.resetModules()
  ;(await import("@/lib/perf/recording")).turnRecordingOn()
  ;({ countStreamMessage } = await import("@/lib/perf/streamMessages"))
  ;({ takeRecords } = await import("@/lib/perf/records"))
  interactions = await import("@/lib/perf/interactions")
})

afterEach(() => {
  vi.runAllTimers()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

it("sums the messages of a minute per type and cause, in UTF-8 bytes", () => {
  const ascii = '{"type":"delta","text":"a"}'
  const nonAscii = '{"type": "delta", "text": "ä€😀"}'
  countStreamMessage(ascii)
  countStreamMessage(nonAscii)
  countStreamMessage("tick", "cursor")
  countStreamMessage(new ArrayBuffer(5))
  interactions.startInteraction("send")
  countStreamMessage(ascii)
  interactions.cancelInteraction("send")

  vi.advanceTimersByTime(WINDOW_MS)

  const utf8Bytes = (text: string) => new TextEncoder().encode(text).length
  expect(socketRecords()).toEqual([
    { name: "delta", cause: "background", count: 2, bytes: utf8Bytes(ascii) + utf8Bytes(nonAscii) },
    { name: "cursor", cause: "background", count: 1, bytes: 4 },
    { name: "binary", cause: "background", count: 1, bytes: 5 },
    { name: "delta", cause: "user", count: 1, bytes: utf8Bytes(ascii) },
  ])
})

it.each([
  ["plain text", "my secret note"],
  ["a type further in", '{"text":"a","type":"secret"}'],
  ["a type that is no name", '{"type":"my secret note"}'],
])("names a message %s as other", (_case, data) => {
  countStreamMessage(data)
  vi.advanceTimersByTime(WINDOW_MS)
  expect(socketRecords().map(({ name }) => name)).toEqual(["other"])
})

it("records each minute on its own, and nothing for a minute without messages", () => {
  countStreamMessage("a")
  vi.advanceTimersByTime(WINDOW_MS)
  expect(socketRecords()).toHaveLength(1)

  vi.advanceTimersByTime(WINDOW_MS)
  expect(socketRecords()).toEqual([])

  countStreamMessage("b")
  vi.advanceTimersByTime(WINDOW_MS)
  expect(socketRecords()).toMatchObject([{ count: 1 }])
})

it("records the running minute when the page gets hidden", () => {
  countStreamMessage("a")
  document.dispatchEvent(new Event("visibilitychange"))
  expect(socketRecords()).toMatchObject([{ count: 1 }])
})

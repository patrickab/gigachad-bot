// The OCR stream's pace and its end: few updates, the whole text, and nothing from a stream that is over.
import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { SSEEvent } from "@/lib/client"
import { useOcrStream } from "../useOcrStream"

const PAST_THE_INTERVAL_MS = 1000

const { createOCRStream } = vi.hoisted(() => ({ createOCRStream: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), createOCRStream }))

/** An OCR stream the test feeds. Like the real one it rejects once aborted. */
function fakeStream() {
  let controller!: ReadableStreamDefaultController<SSEEvent>
  const events = new ReadableStream<SSEEvent>({ start: (started) => { controller = started } })
  const abort = vi.fn(() => controller.error(new DOMException("Aborted", "AbortError")))
  createOCRStream.mockReturnValueOnce(Object.assign(events, { abort }))
  return {
    abort,
    token: (data: string) => controller.enqueue({ event: "token", data }),
    done: () => controller.enqueue({ event: "done", data: "" }),
    errorEvent: (data: string) => controller.enqueue({ event: "error", data }),
    close: () => controller.close(),
    fail: (message: string) => controller.error(new TypeError(message)),
  }
}

const passTime = (milliseconds: number) => act(() => vi.advanceTimersByTimeAsync(milliseconds))

/** The hook on image "first", with every text it showed. */
function renderOcr() {
  const shown: string[] = []
  const hook = renderHook(({ image }) => {
    const ocr = useOcrStream(image, "model")
    if (ocr.output !== shown.at(-1)) shown.push(ocr.output)
    return ocr
  }, { initialProps: { image: "first" } })
  return { ...hook, shown }
}

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

it("shows many tokens of one interval in few updates and the whole text at the end", async () => {
  const stream = fakeStream()
  const { result, shown } = renderOcr()
  const tokens = Array.from({ length: 50 }, (_, index) => `${index} `)

  for (const token of tokens) {
    stream.token(token)
    await passTime(1)
  }
  expect(result.current.streaming).toBe(true)
  stream.done()
  await passTime(0)

  expect(result.current).toMatchObject({ output: tokens.join(""), streaming: false })
  // The empty start, the first token and the end
  expect(shown.length).toBeLessThanOrEqual(3)
})

it("shows waiting text while the stream pauses", async () => {
  const stream = fakeStream()
  const { result } = renderOcr()
  stream.token("a")
  stream.token("b")
  await passTime(PAST_THE_INTERVAL_MS)
  expect(result.current).toMatchObject({ output: "ab", streaming: true })
})

it("keeps an edit made once the stream ended", async () => {
  const stream = fakeStream()
  const { result } = renderOcr()
  stream.token("a")
  stream.token("b")
  stream.done()
  await passTime(0)
  act(() => result.current.setOutput("edited"))
  await passTime(PAST_THE_INTERVAL_MS)
  expect(result.current.output).toBe("edited")
})

it("shows nothing of the previous image once a new one streams", async () => {
  const previous = fakeStream()
  const { result, rerender, shown } = renderOcr()
  await passTime(PAST_THE_INTERVAL_MS)
  previous.token("old")
  await passTime(0)
  previous.token(" late")
  await passTime(0)

  const next = fakeStream()
  rerender({ image: "second" })
  act(() => result.current.setOutput(""))
  await passTime(PAST_THE_INTERVAL_MS)
  expect(result.current).toMatchObject({ output: "", streaming: true })

  next.token("new")
  await passTime(PAST_THE_INTERVAL_MS)
  expect(result.current.output).toBe("new")
  expect(shown).not.toContain("old late")
})

it("updates nothing after an unmount", async () => {
  const stream = fakeStream()
  const { unmount, shown } = renderOcr()
  await passTime(PAST_THE_INTERVAL_MS)
  stream.token("a")
  await passTime(0)
  stream.token("b")
  await passTime(0)
  unmount()
  const shownBefore = [...shown]
  await passTime(PAST_THE_INTERVAL_MS)
  expect(stream.abort).toHaveBeenCalled()
  expect(shown).toEqual(shownBefore)
})

it.each<{ failure: string; breakStream: (stream: ReturnType<typeof fakeStream>) => void; error: unknown }>([
  { failure: "an error event", breakStream: (stream) => stream.errorEvent("model gone"), error: "model gone" },
  { failure: "a lost connection", breakStream: (stream) => stream.fail("connection lost"), error: "connection lost" },
  { failure: "an end without done", breakStream: (stream) => stream.close(), error: expect.any(String) },
])("gives $failure apart from the text recognised so far, until a new image", async ({ breakStream, error }) => {
  const stream = fakeStream()
  const { result, rerender } = renderOcr()
  stream.token("x^2")
  await passTime(0)
  stream.token(" + 1")
  breakStream(stream)
  await passTime(0)
  expect(result.current).toMatchObject({ output: "x^2 + 1", streaming: false, error })

  fakeStream()
  rerender({ image: "second" })
  expect(result.current).toMatchObject({ streaming: true, error: null })
})

it("shows no error for an abort", async () => {
  const stream = fakeStream()
  const { result } = renderOcr()
  stream.token("x^2")
  await passTime(PAST_THE_INTERVAL_MS)
  stream.abort()
  await passTime(PAST_THE_INTERVAL_MS)
  expect(result.current).toMatchObject({ output: "x^2", streaming: false, error: null })
})

it("leaves a model's reasoning out of the text, also while its tags arrive in pieces", async () => {
  const stream = fakeStream()
  const { result, shown } = renderOcr()
  for (const token of ["<thou", "ght>\nsecret", " plan\n</thou", "ght>\n\nx^2"]) {
    stream.token(token)
    await passTime(PAST_THE_INTERVAL_MS)
  }
  stream.done()
  await passTime(0)
  expect(result.current).toMatchObject({ output: "x^2", streaming: false })
  expect(new Set(shown)).toEqual(new Set(["", "x^2"]))
})

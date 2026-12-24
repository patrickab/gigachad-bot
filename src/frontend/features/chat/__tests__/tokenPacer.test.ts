// The pace at which streamed text is handed on, on a scheduler the test drives.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { createTokenPacer } from "../tokenPacer"

function setup() {
  let now = 0
  let pending: (() => void) | null = null
  const out: string[] = []
  const scheduler = {
    request: (cb: () => void) => ((pending = cb), 1),
    cancel: () => void (pending = null),
  }
  performance.now = () => now
  const pacer = createTokenPacer((t) => out.push(t), scheduler)
  const tick = (ms: number) => {
    now += ms
    const cb = pending
    pending = null
    cb?.()
  }
  return { pacer, out, tick, text: () => out.join("") }
}

describe("createTokenPacer", () => {
  it("starts with the first frame, then paces without losing text", () => {
    const { pacer, tick, text } = setup()
    pacer.push("a".repeat(200))
    tick(16)
    expect(text().length).toBeGreaterThan(0)
    for (let i = 0; i < 200; i++) tick(16)
    expect(text()).toBe("a".repeat(200))
  })

  it("emits at most once per 12 ms, so a 144 Hz display renders every other frame", () => {
    const { pacer, out, tick, text } = setup()
    pacer.push("x".repeat(400))
    for (let i = 0; i < 20; i++) tick(7)
    expect(out.length).toBe(10)
    for (let i = 0; i < 400; i++) tick(7)
    expect(text()).toBe("x".repeat(400))
  })

  it("waits twice the drawing time of the last emit, and the whole text still arrives in order", async () => {
    let now = 0
    let pending: (() => void) | null = null
    let text = ""
    const emitTimes: number[] = []
    performance.now = () => now
    const pacer = createTokenPacer(
      (chunk) => {
        emitTimes.push(now)
        text += chunk
        // Drawn in a microtask, as React does
        queueMicrotask(() => (now += 40))
      },
      { request: (callback) => ((pending = callback), 1), cancel: () => (pending = null) },
    )
    const reply = Array.from({ length: 200 }, (_, i) => `word${i} `).join("")
    pacer.push(reply)
    for (let i = 0; i < 2000 && pending; i++) {
      now += 4
      const callback: () => void = pending
      pending = null
      callback()
      await Promise.resolve()
    }
    const gaps = emitTimes.slice(1).map((time, i) => time - emitTimes[i])
    expect(gaps.length).toBeGreaterThan(1)
    expect(Math.min(...gaps)).toBeGreaterThanOrEqual(80)
    expect(text).toBe(reply)
  })

  it("flush emits the rest at once", () => {
    const { pacer, tick, text } = setup()
    pacer.push("hello world")
    tick(16)
    pacer.flush()
    expect(text()).toBe("hello world")
  })

  it("finish resolves after draining", async () => {
    const { pacer, tick, text } = setup()
    pacer.push("b".repeat(100))
    const done = pacer.finish()
    for (let i = 0; i < 100; i++) tick(16)
    await done
    expect(text()).toBe("b".repeat(100))
  })

  it("does not split surrogate pairs", () => {
    const { pacer, out, tick } = setup()
    pacer.push("😀".repeat(50))
    for (let i = 0; i < 300; i++) tick(16)
    expect(out.every((chunk) => !/[\ud800-\udbff]$/.test(chunk))).toBe(true)
    expect(out.join("")).toBe("😀".repeat(50))
  })
})

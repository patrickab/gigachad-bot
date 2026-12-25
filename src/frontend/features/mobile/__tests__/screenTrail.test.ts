// Back on the phone goes to a phone screen only where the browser's history holds one before the shown screen.
// @vitest-environment node
import { beforeEach, describe, expect, it, vi } from "vitest"

const router = { replace: () => {} }
let trail: typeof import("../screenTrail")

describe("screenTrail", () => {
  beforeEach(async () => {
    vi.resetModules()
    trail = await import("../screenTrail")
  })

  it("counts a screen that replaced the first one as the first one", () => {
    trail.noteScreen("a")
    trail.replaceScreen(router, "b")
    trail.noteScreen("b")
    expect(trail.hasScreenBefore()).toBe(false)
  })

  it("keeps the screen before a replaced one, and forgets a left one", () => {
    trail.noteScreen("list")
    trail.noteScreen("new")
    trail.replaceScreen(router, "thread")
    trail.noteScreen("thread")
    expect(trail.hasScreenBefore()).toBe(true)
    trail.noteScreen("list")
    expect(trail.hasScreenBefore()).toBe(false)
  })
})

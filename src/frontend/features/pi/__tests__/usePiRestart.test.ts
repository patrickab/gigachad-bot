// `usePiRestart`: Alt+R closes, reopens and reattaches an idle session, only notifies during a turn, shows a failed close,
// and leaves Ctrl+R and other chords to the browser. `closePiSession` is the faked boundary.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, renderHook, waitFor } from "@testing-library/react"
import { closePiSession } from "@/lib/backend/api"
import { liveSession } from "../liveSession"
import { RESTART_WAITS_FOR_TURN, usePiRestart } from "../usePiRestart"

vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  closePiSession: vi.fn(),
}))

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

/** Dispatch a keydown on window, return whether a handler prevented it. */
function press(init: KeyboardEventInit): boolean {
  const event = new KeyboardEvent("keydown", { key: "r", code: "KeyR", cancelable: true, ...init })
  window.dispatchEvent(event)
  return event.defaultPrevented
}

/** The hook for session `s1` with spies on what it reaches. */
function renderRestart({ running = false, active = true } = {}) {
  const calls: string[] = []
  vi.mocked(closePiSession).mockImplementation(async () => { calls.push("close") })
  const reopen = vi.fn(async () => { calls.push("reopen") })
  const reattach = vi.spyOn(liveSession("s1"), "reattach").mockImplementation(() => { calls.push("reattach") })
  const notify = vi.fn()
  const hook = renderHook(() => usePiRestart({ sessionId: "s1", reopen, running, notify, active }))
  return { calls, reopen, reattach, notify, hook }
}

describe("usePiRestart", () => {
  it("closes, reopens and reattaches the idle session on Alt+R", async () => {
    const { calls, notify } = renderRestart()

    expect(press({ altKey: true })).toBe(true)

    await waitFor(() => expect(calls).toEqual(["close", "reopen", "reattach"]))
    expect(closePiSession).toHaveBeenCalledWith("s1")
    expect(notify).not.toHaveBeenCalled()
  })

  it("only says the restart waits during a turn", async () => {
    const { calls, notify } = renderRestart({ running: true })

    expect(press({ altKey: true })).toBe(true)

    await waitFor(() => expect(notify).toHaveBeenCalledWith(RESTART_WAITS_FOR_TURN, "info"))
    expect(calls).toEqual([])
  })

  it("shows the error when the close rejects, without reopening", async () => {
    const { reopen, reattach, notify } = renderRestart()
    vi.mocked(closePiSession).mockRejectedValue(new Error("pi-host offline"))

    press({ altKey: true })

    await waitFor(() => expect(notify).toHaveBeenCalledWith(expect.stringContaining("pi-host offline"), "error"))
    expect(reopen).not.toHaveBeenCalled()
    expect(reattach).not.toHaveBeenCalled()
  })

  it.each([
    { case: "without a Pi tab in front", active: false, init: { altKey: true } },
    { case: "Ctrl+R", active: true, init: { ctrlKey: true } },
    { case: "Ctrl+Shift+R", active: true, init: { ctrlKey: true, shiftKey: true } },
    { case: "Alt+Shift+R", active: true, init: { altKey: true, shiftKey: true } },
  ])("leaves the key alone: $case", ({ active, init }) => {
    const { calls, notify } = renderRestart({ active })

    expect(press(init)).toBe(false)
    expect(calls).toEqual([])
    expect(notify).not.toHaveBeenCalled()
  })
})

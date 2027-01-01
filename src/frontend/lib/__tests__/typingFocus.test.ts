// When the app goes quiet while a message is typed, and what ends it.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { installTypingFocus } from "@/lib/typingFocus"

const isQuiet = () => document.documentElement.hasAttribute("data-typing")
const editor = () => document.querySelector<HTMLElement>("[data-composer] textarea")!
const search = () => document.querySelector<HTMLElement>("#search")!

/** One character every `pauseMs` for `totalMs`, the first at once. */
function type(target: HTMLElement, totalMs: number, pauseMs = 200) {
  target.dispatchEvent(new InputEvent("input", { bubbles: true }))
  for (let passed = pauseMs; passed <= totalMs; passed += pauseMs) {
    vi.advanceTimersByTime(pauseMs)
    target.dispatchEvent(new InputEvent("input", { bubbles: true }))
  }
}

function movePointer(movementX: number) {
  const event = new MouseEvent("pointermove", { bubbles: true })
  Object.defineProperties(event, { movementX: { value: movementX }, movementY: { value: 0 } })
  document.body.dispatchEvent(event)
}

let uninstall: () => void

beforeEach(() => {
  vi.useFakeTimers()
  document.body.innerHTML = `<div data-composer><textarea></textarea><button>Send</button></div><input id="search">`
  uninstall = installTypingFocus()
  editor().focus()
})

afterEach(() => {
  uninstall()
  vi.useRealTimers()
  document.body.innerHTML = ""
})

describe("typing focus", () => {
  it.each([
    ["a few characters", () => type(editor(), 1_000), false],
    ["a few seconds of typing", () => type(editor(), 3_000), true],
    ["single characters with long pauses", () => type(editor(), 12_000, 2_500), false],
    ["typing into another field", () => type(search(), 5_000), false],
  ])("after %s", (_case, act, quiet) => {
    act()
    expect(isQuiet()).toBe(quiet)
  })

  it.each([
    ["a pause", () => vi.advanceTimersByTime(60_000), true],
    ["a resting pointer", () => movePointer(0), true],
    ["a moved pointer", () => movePointer(2), false],
    ["a press", () => document.body.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true })), false],
    ["Escape", () => editor().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })), false],
    ["the focus on a control of the composer", () => document.querySelector("button")!.focus(), false],
    ["the focus elsewhere", () => search().focus(), false],
  ])("once quiet, after %s", (_case, act, quiet) => {
    type(editor(), 3_000)
    act()
    expect(isQuiet()).toBe(quiet)
  })

  it("counts from the start again once it ended", () => {
    type(editor(), 3_000)
    movePointer(2)
    type(editor(), 1_000)
    expect(isQuiet()).toBe(false)
  })
})

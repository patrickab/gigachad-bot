// Leaves behind all that vitest.runner.ts undoes, and two things that must fail this file: ../sharedWorker.test.ts
import { expect, test } from "vitest"
import { state } from "./state"

test("leaves its changes behind", () => {
  const leak = () => { document.title = "leaked" }
  state.isChanged = true
  Object.assign(globalThis, { leakedGlobal: true })
  window.innerWidth = 1
  performance.now = () => 0
  URL.createObjectURL = () => "leaked"
  Element.prototype.scrollIntoView = leak
  Object.defineProperty(document.documentElement, "clientWidth", { configurable: true, value: 1 })
  document.body.innerHTML = "<p>leaked</p>"
  document.body.className = "leaked"
  sessionStorage.setItem("leaked", "true")
  for (const target of [window, document, document.body]) target.addEventListener("leak", leak)
  setInterval(leak, 1)

  requestAnimationFrame(() => { throw new Error("a frame failed") })
  Object.defineProperty(globalThis, "permanentGlobal", { value: true })
  expect(state.isChanged).toBe(true)
})

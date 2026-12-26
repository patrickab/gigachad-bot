// Runs after 1-leaking.sample.ts in the same worker and must find nothing of it: ../sharedWorker.test.ts
import { expect, test } from "vitest"
import { state } from "./state"

test("shares the worker", () => {
  expect(globalThis).toHaveProperty("permanentGlobal")
})

test("finds fresh modules, globals and classes", async () => {
  expect(state.isChanged).toBe(false)
  expect(globalThis).not.toHaveProperty("leakedGlobal")
  expect(window.innerWidth).toBeGreaterThan(1)
  expect(performance.now()).toBeGreaterThan(0)
  expect(URL.createObjectURL?.(new Blob())).not.toBe("leaked")
  expect(Element.prototype.scrollIntoView).toBeUndefined()
})

test("finds an empty page without listeners and timers", async () => {
  expect(document.documentElement.clientWidth).toBe(0)
  expect(document.body.outerHTML).toBe("<body></body>")
  expect(sessionStorage).toHaveLength(0)
  for (const target of [window, document, document.body]) target.dispatchEvent(new Event("leak"))
  await new Promise((resolve) => setTimeout(resolve, 20))
  expect(document.title).toBe("")
})

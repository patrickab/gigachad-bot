// Copying without the clipboard API, as on a page served over plain http.
import { afterEach, expect, it, vi } from "vitest"
import { copyText } from "../copyText"

afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(document, "execCommand")
  document.body.replaceChildren()
})

it("copies through a textarea without navigator.clipboard and gives the focus back", () => {
  vi.stubGlobal("navigator", {})
  const field = document.body.appendChild(document.createElement("input"))
  field.focus()
  let copied: string | undefined
  document.execCommand = vi.fn(() => {
    copied = document.querySelector("textarea")?.value
    return true
  })

  copyText("yanked line")

  expect(copied).toBe("yanked line")
  expect(document.querySelector("textarea")).toBeNull()
  expect(document.activeElement).toBe(field)
})

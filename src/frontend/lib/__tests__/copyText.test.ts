// Copying text with the clipboard API and without it, as on a page served over plain http, and what the caller learns of it.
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

const accepts = async () => {}
const refuses = async () => { throw new DOMException("Write permission denied", "NotAllowedError") }

it.each([
  ["the clipboard takes it", { clipboard: { writeText: accepts } }, false, true],
  ["there is no clipboard and the textarea copies", {}, true, true],
  ["the clipboard refuses and the textarea copies", { clipboard: { writeText: refuses } }, true, true],
  ["there is no clipboard and the textarea refuses", {}, false, false],
  ["both refuse", { clipboard: { writeText: refuses } }, false, false],
])("tells the caller the outcome when %s", async (_case, browser, textareaCopies, isCopied) => {
  vi.stubGlobal("navigator", browser)
  document.execCommand = () => textareaCopies

  expect(await copyText("line").then(() => true, () => false)).toBe(isCopied)
  expect(document.querySelector("textarea")).toBeNull()
})

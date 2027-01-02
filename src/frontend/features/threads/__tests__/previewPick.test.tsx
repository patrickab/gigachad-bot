// Pointing at an element: the picker script of the preview gate, and the chip the agent reads.
import { readFileSync } from "node:fs"
import path from "node:path"
import { afterEach, expect, it, vi } from "vitest"
import { fireEvent } from "@testing-library/react"
import { pickedElementChip, type PickedElement } from "../previewPick"

const APP = "https://app.example"
const script = readFileSync(path.resolve(__dirname, "../../../../backend/preview_picker.js"), "utf8")
  .replace("__IS_APP__", `const isApp = (origin) => origin === "${APP}"`)

// The script's listeners stay for the file, as they do on a page
const answers = vi.spyOn(window, "postMessage").mockImplementation(() => {})
new Function(script)()

function ask(type: string, origin = APP) {
  window.dispatchEvent(new MessageEvent("message", { data: { type }, origin, source: window }))
}

afterEach(() => {
  ask("gigachad.pick-stop")
  answers.mockClear()
  document.body.innerHTML = ""
})

it("answers with the clicked element and keeps the click from the page", () => {
  document.body.innerHTML = `<main><button>One</button><button aria-label="Save">Two</button></main>`
  const button = document.querySelectorAll("button")[1]
  const onClick = vi.fn()
  button.addEventListener("click", onClick)

  ask("gigachad.pick-start")
  fireEvent.click(button)
  fireEvent.click(button)

  expect(onClick).toHaveBeenCalledTimes(1)
  expect(answers.mock.calls.map(([message]) => (message as { type: string }).type)).toEqual(["gigachad.pick-ready", "gigachad.picked"])
  const { element } = answers.mock.calls[1][0] as { element: PickedElement }
  expect(element).toMatchObject({ tag: "button", label: "Save" })
  expect(document.querySelectorAll(element.selector)).toHaveLength(1)
  expect(document.querySelector(element.selector)).toBe(button)
})

it("answers null for Escape and nothing to another site", () => {
  ask("gigachad.pick-start", "https://evil.example")
  expect(answers).not.toHaveBeenCalled()

  ask("gigachad.pick-start")
  fireEvent.keyDown(document.body, { key: "Escape" })
  expect(answers).toHaveBeenLastCalledWith({ type: "gigachad.picked", element: null }, APP)
})

it("words the element for the agent", () => {
  const chip = pickedElementChip({
    page: "/preview/8101/?a=1", tag: "button", label: "", text: "Save changes", selector: "#save", components: ["SaveButton", "Toolbar"],
    box: [10, 20, 80, 24], viewport: [1200, 800],
  })

  expect(chip.label).toBe("button: Save changes")
  expect(chip.text).toContain("Selector: #save")
  expect(chip.text).toContain("SaveButton, Toolbar")
})

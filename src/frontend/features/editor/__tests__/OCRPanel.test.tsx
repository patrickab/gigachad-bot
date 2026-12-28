// What the OCR panel shows and hands on: a confirmed text, a failed recognition and a pasted image that cannot be read.
import { createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, expect, it, vi } from "vitest"
import type { SSEEvent } from "@/lib/client"
import { OCRPanel } from "../OCRPanel"

const { createOCRStream } = vi.hoisted(() => ({ createOCRStream: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), createOCRStream }))

const IMAGE = "data:image/png;base64,AAAA"

/** The panel on an image whose recognition gives `text` and then fails with "model gone". */
async function renderFailedPanel(text: string) {
  async function* events(): AsyncGenerator<SSEEvent> {
    if (text) yield { event: "token", data: text }
    yield { event: "error", data: "model gone" }
  }
  createOCRStream.mockImplementation(() => Object.assign(events(), { abort: () => {} }))
  const onComplete = vi.fn()
  render(<OCRPanel image={IMAGE} model="model" onComplete={onComplete} onClose={() => {}} />)
  expect(await screen.findByRole("alert")).toHaveTextContent("model gone")
  return { onComplete }
}

const confirmButton = () => screen.getByRole("button", { name: "Confirm" })
const consoleField = () => screen.getByRole<HTMLTextAreaElement>("textbox")

// jsdom has no layout, the assistant sidebar scrolls to its end
beforeAll(() => { Element.prototype.scrollTo = () => {} })
afterEach(() => { vi.restoreAllMocks() })

it("shows a failure beside the recognised text and confirms only the text", async () => {
  const { onComplete } = await renderFailedPanel("x^2")
  expect(consoleField().value).toBe("x^2")
  fireEvent.click(confirmButton())
  expect(onComplete).toHaveBeenCalledExactlyOnceWith("x^2")
})

it("confirms nothing after a failure without text, by button or shortcut", async () => {
  const { onComplete } = await renderFailedPanel("")
  expect(consoleField().value).toBe("")
  expect(confirmButton()).toBeDisabled()
  fireEvent.keyDown(document.body, { key: "Enter", ctrlKey: true })
  expect(onComplete).not.toHaveBeenCalled()
})

it("ends the stream when the text is confirmed while it still arrives", async () => {
  async function* events(): AsyncGenerator<SSEEvent> {
    yield { event: "token", data: "x^2" }
    await new Promise(() => {})
  }
  const abort = vi.fn()
  createOCRStream.mockImplementation(() => Object.assign(events(), { abort }))
  const onComplete = vi.fn()
  render(<OCRPanel image={IMAGE} model="model" onComplete={onComplete} onClose={() => {}} />)
  await waitFor(() => expect(consoleField().value).toBe("x^2"))

  fireEvent.click(confirmButton())

  expect(abort).toHaveBeenCalled()
  expect(onComplete).toHaveBeenCalledExactlyOnceWith("x^2")
  expect(screen.queryByText("Streaming...")).toBeNull()
})

it("reports a pasted image that cannot be read", async () => {
  await renderFailedPanel("x^2")
  fireEvent.keyDown(document.body, { key: "r", altKey: true })
  expect(screen.queryByRole("alert")).toBeNull()

  vi.spyOn(FileReader.prototype, "readAsDataURL").mockImplementation(function (this: FileReader) {
    this.onerror?.(new ProgressEvent("error") as ProgressEvent<FileReader>)
  })
  const paste = createEvent.paste(document.body)
  const item = { type: "image/png", getAsFile: () => new File(["x"], "pasted.png", { type: "image/png" }) }
  Object.defineProperty(paste, "clipboardData", { value: { items: [item] } })
  fireEvent(document.body, paste)

  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Could not read the pasted image"))
  expect(consoleField().value).toBe("")
})

// The phone's composer: dictation never sends what is typed, a picked file joins a typed text, and a send settles its draft
// whether or not its screen is still shown.
import { StrictMode } from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { MobileComposer, type MobileComposerProps } from "../MobileComposer"

const KEY = "thread:t1"
const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

beforeEach(() => stored.clear())
afterEach(() => { Reflect.deleteProperty(navigator, "mediaDevices") })

const field = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Message" })
const type = (text: string) => fireEvent.change(field(), { target: { value: text } })
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const compose = (onSend: MobileComposerProps["onSend"], draftKey = KEY) =>
  render(<MobileComposer isRunning={false} accept="*/*" draftKey={draftKey} onSend={onSend} />)

/** Pick `file` as a browser does: clearing the input's value empties its file list. */
function pick(file: File) {
  const input = screen.getByLabelText<HTMLInputElement>("Files to attach")
  let picked = [file]
  Object.defineProperty(input, "files", { configurable: true, get: () => picked })
  Object.defineProperty(input, "value", { configurable: true, get: () => "", set: () => { picked = [] } })
  fireEvent.change(input)
}

it("does not send the draft when the microphone is tapped", () => {
  const getUserMedia = vi.fn(() => new Promise<MediaStream>(() => {}))
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } })
  const onSend = vi.fn(async () => {})
  compose(onSend)
  type("fix the")
  press("Start dictation")
  expect(getUserMedia).toHaveBeenCalled()
  expect(onSend).not.toHaveBeenCalled()
  press("Send")
  expect(onSend).toHaveBeenCalledTimes(1)
})

it("sends a file picked after typing", async () => {
  const onSend = vi.fn(async () => {})
  compose(onSend)
  type("look at this")
  const file = new File(["x"], "notes.txt", { type: "text/plain" })
  pick(file)
  expect(screen.getByRole("button", { name: "Remove notes.txt" })).toBeInTheDocument()
  press("Send")
  await waitFor(() => expect(onSend).toHaveBeenCalledWith("look at this", "prompt", [file]))
})

it("forgets a message whose send ended after its screen was left", async () => {
  const sending = Promise.withResolvers<void>()
  const first = compose(() => sending.promise)
  type("look at this")
  press("Send")
  expect(stored.get(`mobile-draft:${KEY}`)).toBe("look at this")
  first.unmount()
  await act(async () => sending.resolve())
  expect(stored.size).toBe(0)
  compose(async () => {})
  expect(field().value).toBe("")
})

it("does not send the draft again from a screen opened while it is on its way, and gives it back when it fails", async () => {
  const sending = Promise.withResolvers<void>()
  const first = compose(() => sending.promise)
  type("look at this")
  pick(new File(["x"], "notes.txt", { type: "text/plain" }))
  press("Send")
  first.unmount()
  const again = vi.fn(async () => {})
  compose(again)
  expect(field().value).toBe("")
  type("next")
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  await act(async () => sending.reject(new Error("connection lost")))
  expect(field().value).toBe("look at this\n\nnext")
  expect(screen.getByRole("button", { name: "Remove notes.txt" })).toBeInTheDocument()
  expect(screen.getByText("connection lost")).toBeInTheDocument()
  expect(again).not.toHaveBeenCalled()
})

it("shows a picked photo until it is removed", () => {
  const live = new Set<string>()
  let count = 0
  vi.stubGlobal("URL", Object.assign(URL, {
    createObjectURL: () => { const url = `blob:${++count}`; live.add(url); return url },
    revokeObjectURL: (url: string) => { live.delete(url) },
  }))
  render(<StrictMode><MobileComposer isRunning={false} accept="*/*" draftKey="thread:photo" onSend={async () => {}} /></StrictMode>)
  pick(new File(["x"], "cat.gif", { type: "image/gif" }))
  type("a cat")
  expect(live).toContain(screen.getByRole("img", { name: "cat.gif" }).getAttribute("src"))
  press("Remove cat.gif")
  expect(live.size).toBe(0)
})

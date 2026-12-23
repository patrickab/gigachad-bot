// The plugin tab over a stubbed backend: a compiled page with live data, and what its author sees when it is broken.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

const client = vi.hoisted(() => ({
  loadPluginPage: vi.fn(),
  callPluginAction: vi.fn(),
  watchPlugin: vi.fn(),
  fileViewerRawUrl: (path: string) => `raw:${path}`,
}))
vi.mock("@/lib/client", () => client)
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <p>{content}</p> }))

import { PluginTab } from "../PluginTab"

// What `bun build --format=cjs` makes of a page
const PAGE = `
const { jsx, jsxs } = require("react/jsx-runtime")
const { useAction, Table, Markdown } = require("gigachad")
module.exports = { default: function Page() {
  const { data, error } = useAction("runs")
  return jsxs("div", { children: [error, jsx(Markdown, { content: "Runs" }), jsx(Table, { rows: data ?? [], sort: "-loss" })] })
} }`
const page = (source: string, kind = "tsx") => client.loadPluginPage.mockResolvedValue({ kind, source })

let emit: (event: "changed" | "reload") => void
beforeEach(() => {
  client.watchPlugin.mockImplementation((_slug, _name, onEvent) => {
    emit = onEvent
    return () => {}
  })
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

const show = () => render(<PluginTab slug="frog" name="lab" title="Lab" />)
const names = () => screen.getAllByRole("row").slice(1).map((row) => within(row).getAllByRole("cell")[0].textContent)

it("shows an action's rows sorted, and reads them again when the data changed", async () => {
  page(PAGE)
  client.callPluginAction.mockResolvedValueOnce([{ name: "a", loss: 1 }, { name: "b", loss: null }, { name: "c", loss: 2 }])
  show()
  await waitFor(() => expect(names()).toEqual(["c", "a", "b"]))
  fireEvent.click(screen.getByRole("button", { name: "loss" }))
  expect(names()).toEqual(["a", "c", "b"])

  client.callPluginAction.mockResolvedValueOnce([{ name: "d", loss: 3 }])
  act(() => emit("changed"))
  await waitFor(() => expect(names()).toEqual(["d"]))
  expect(client.callPluginAction).toHaveBeenLastCalledWith("frog", "lab", "runs", {})
})

it("keeps the last rows when a read fails and shows why", async () => {
  page(PAGE)
  client.callPluginAction.mockResolvedValueOnce([{ name: "a", loss: 1 }]).mockRejectedValueOnce(new Error("no such run"))
  show()
  await waitFor(() => expect(names()).toEqual(["a"]))
  act(() => emit("changed"))
  await screen.findByText(/no such run/)
  expect(names()).toEqual(["a"])
})

it("costs one more read however many changes arrive during a read", async () => {
  page(PAGE)
  const { promise, resolve } = Promise.withResolvers<unknown[]>()
  client.callPluginAction.mockReturnValueOnce(promise).mockResolvedValue([{ name: "new", loss: 1 }])
  show()
  await waitFor(() => expect(client.callPluginAction).toHaveBeenCalledTimes(1))
  act(() => { emit("changed"); emit("changed"); emit("changed") })
  resolve([])
  await waitFor(() => expect(names()).toEqual(["new"]))
  expect(client.callPluginAction).toHaveBeenCalledTimes(2)
})

it("shows a page's failure and loads it again once its files changed", async () => {
  client.loadPluginPage.mockRejectedValueOnce(new Error("page.tsx:1:12 Expected JSX"))
  show()
  await screen.findByText(/Expected JSX/)
  page(`module.exports = { default: () => "fixed" }`)
  act(() => emit("reload"))
  await screen.findByText("fixed")
})

it("names an import the app does not provide", async () => {
  page(`require("lodash")`)
  show()
  await screen.findByText(/cannot import "lodash"/)
})

it("lets page.html call its actions and hear of changes, answering that frame only", async () => {
  page("<p>hi</p>", "html")
  client.callPluginAction.mockResolvedValue([1])
  show()
  const frame = await screen.findByTitle<HTMLIFrameElement>("Lab")
  expect(frame.getAttribute("sandbox")).toBe("allow-scripts")
  expect(frame.srcdoc).toContain("window.gigachad")
  const posted = vi.spyOn(frame.contentWindow!, "postMessage").mockImplementation(() => {})
  const receive = (data: unknown, source: Window) => act(() => { window.dispatchEvent(new MessageEvent("message", { data, source })) })
  receive({ type: "gigachad:plugin-call", id: 1, action: "runs", input: {} }, window)
  expect(client.callPluginAction).not.toHaveBeenCalled()
  receive({ type: "gigachad:plugin-ready" }, frame.contentWindow!)
  receive({ type: "gigachad:plugin-call", id: 1, action: "runs", input: {} }, frame.contentWindow!)
  await waitFor(() => expect(posted).toHaveBeenCalledWith({ type: "gigachad:plugin-result", id: 1, result: [1] }, "*"))
  act(() => emit("changed"))
  expect(posted).toHaveBeenLastCalledWith({ type: "gigachad:plugin-changed" }, "*")
})

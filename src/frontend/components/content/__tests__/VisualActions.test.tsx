// Copy and Save of a visual (`VisualActions`): only on outputs, a failed copy, nothing stored before Save, and where a saved one goes.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { VisualActions, visualFileName, VisualOutputs, type Visual } from "@/components/content/VisualActions"
import { ApiError, createDocument } from "@/lib/client"

vi.mock("@/lib/client", async (original) => ({ ...await original<typeof import("@/lib/client")>(), createDocument: vi.fn(async () => ({})) }))
vi.mock("@/contexts/TabContext", async (original) => ({ ...await original<typeof import("@/contexts/TabContext")>(), useTabValue: () => ({ tab: { projectSlug: "physics" } }) }))

const visual: Visual = { name: "Sine", extension: ".plot.json", content: () => "{}", copy: async () => {} }
const store = vi.mocked(createDocument)

// In braces: Vitest calls a function that `beforeEach` returns as its cleanup
beforeEach(() => { store.mockReset().mockResolvedValue({} as never) })

const openForm = () => {
  render(<VisualOutputs><VisualActions visual={visual} /></VisualOutputs>)
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
}
const submit = () => fireEvent.submit(screen.getByRole("textbox", { name: "Name" }))

it("offers nothing on a visual that is no output, such as one of a saved document", () => {
  render(<VisualActions visual={visual} />)

  expect(screen.queryByRole("button")).toBeNull()
})

it("stores a visual only once the user saves it, under the edited name in the tab's project", async () => {
  openForm()
  expect(store).not.toHaveBeenCalled()

  fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: "Damped sine" } })
  submit()

  await waitFor(() => expect(store).toHaveBeenCalledExactlyOnceWith("physics", "Damped sine.plot.json", "{}"))
  expect(await screen.findByRole("button", { name: "Saved, save again" })).toBeInTheDocument()
})

it("stores among the loose notes when Global is chosen", async () => {
  openForm()
  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  submit()

  await waitFor(() => expect(store).toHaveBeenCalledExactlyOnceWith("", "Sine.plot.json", "{}"))
})

it("keeps the form open and says so when the name is taken", async () => {
  store.mockImplementation(async () => { throw new ApiError("exists", 409) })
  openForm()
  submit()

  expect(await screen.findByText("This name is taken")).toBeInTheDocument()
  expect(screen.getByRole("textbox", { name: "Name" })).toBeInTheDocument()
})

it("shows a failed copy as failed, until the next one works", async () => {
  const copy = vi.fn<Visual["copy"]>().mockRejectedValueOnce(new Error("refused")).mockResolvedValueOnce()
  render(<VisualOutputs><VisualActions visual={{ ...visual, copy }} /></VisualOutputs>)

  fireEvent.click(screen.getByRole("button", { name: "Copy" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not copy")
  expect(screen.queryByRole("button", { name: "Copied" })).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Copy failed" }))
  expect(await screen.findByRole("button", { name: "Copied" })).toBeInTheDocument()
  expect(screen.queryByRole("alert")).toBeNull()
})

it("makes a file name of any title", () => {
  expect(visualFileName(" a/b\\c ", ".diagram.md")).toBe("a b c.diagram.md")
  expect(visualFileName("../x", ".diagram.md")).not.toContain("/")
  expect(visualFileName("  ", ".diagram.md")).toBe("")
})

// An image preview opens outside the element that asked for it, which may clip it, yet leaves the screen with its tab.
// A text preview in Neovim tells why its text could not be saved.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { Attachment } from "@/lib/domain/types"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"
import type { ContentChange } from "@/features/conversation/preview/AttachmentView"
import { NeovimAttachment } from "@/features/conversation/preview/NeovimAttachment"
import { saveOpenDocument } from "@/features/editor/openDocuments"

/** `:w` of the stubbed Neovim, which `saveUnsaved` runs too. */
const neovim = vi.hoisted(() => ({ write: async (): Promise<unknown> => undefined }))
vi.mock("@/features/editor/NeovimEditor", () => ({
  NeovimEditor: () => null,
  useNeovimTerminal: (_document: unknown, save: (text: string, path: string, base: string) => Promise<unknown>) => {
    neovim.write = () => save("typed", "notes.md", "stored")
    return { saveUnsaved: () => neovim.write(), terminal: null, status: { state: "running" }, restart: () => {} }
  },
}))

const tab = vi.hoisted(() => ({ isActive: true }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => tab.isActive,
}))

const image = { name: "plot.png", mime: "image/png", url: "/plot.png" } as Attachment

beforeEach(() => { tab.isActive = true })

it("drops the reason of a refused save once :w succeeds", async () => {
  const onContentChange = vi.fn<ContentChange>().mockRejectedValueOnce(new Error("Disk full"))
  const attachment = { name: "notes.md", mime: "text/markdown", content: "stored" } as Attachment
  render(<NeovimAttachment editorId="preview" attachment={attachment} content="stored" onContentChange={onContentChange} onClose={vi.fn()} />)
  await act(async () => { await saveOpenDocument("preview") })
  expect(screen.getByRole("alert")).toHaveTextContent("Disk full")

  await act(async () => { await neovim.write() })
  expect(screen.queryByRole("alert")).toBeNull()
})

it("opens an image outside its transcript and closes it", async () => {
  const onClose = vi.fn()
  const { container } = render(<AttachmentPreview attachment={image} onClose={onClose} />)
  expect(container).not.toContainElement(await screen.findByRole("dialog"))
  fireEvent.click(screen.getByRole("button", { name: "Close" }))
  expect(onClose).toHaveBeenCalledOnce()
})

it("shows an image only while its tab is in front", () => {
  const onClose = vi.fn()
  const { rerender } = render(<AttachmentPreview attachment={image} onClose={onClose} />)
  tab.isActive = false
  rerender(<AttachmentPreview attachment={image} onClose={onClose} />)
  expect(screen.queryByRole("dialog")).toBeNull()
  tab.isActive = true
  rerender(<AttachmentPreview attachment={image} onClose={onClose} />)
  expect(screen.getByRole("dialog")).toBeInTheDocument()
  expect(onClose).not.toHaveBeenCalled()
})

it("walks its images with the arrow keys and stops at both ends", () => {
  const images = [image, { ...image, name: "second.png", url: "/second.png" }]
  const onSelect = vi.fn()
  const { rerender } = render(<AttachmentPreview attachment={images[0]} onClose={vi.fn()} browsing={{ images, onSelect }} />)
  fireEvent.keyDown(window, { key: "ArrowLeft" })
  fireEvent.keyDown(window, { key: "ArrowRight" })
  expect(onSelect.mock.calls).toEqual([[images[1]]])
  rerender(<AttachmentPreview attachment={{ ...images[1] }} onClose={vi.fn()} browsing={{ images, onSelect }} />)
  fireEvent.keyDown(window, { key: "ArrowRight" })
  fireEvent.keyDown(window, { key: "ArrowLeft" })
  expect(onSelect.mock.calls).toEqual([[images[1]], [images[0]]])
  // A field over the image keeps its caret keys
  const field = document.body.appendChild(document.createElement("input"))
  expect(fireEvent.keyDown(field, { key: "ArrowLeft" })).toBe(true)
  field.remove()
  expect(onSelect).toHaveBeenCalledTimes(2)
})

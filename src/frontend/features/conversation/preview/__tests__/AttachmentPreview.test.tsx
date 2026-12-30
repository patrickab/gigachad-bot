// An image preview opens outside the element that asked for it, which may clip it, yet leaves the screen with its tab.
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { Attachment } from "@/lib/domain/types"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"

const tab = vi.hoisted(() => ({ isActive: true }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => tab.isActive,
}))

const image = { name: "plot.png", mime: "image/png", url: "/plot.png" } as Attachment

beforeEach(() => { tab.isActive = true })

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

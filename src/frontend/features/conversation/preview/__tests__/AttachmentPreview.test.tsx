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
  fireEvent.click(screen.getByRole("button", { name: "Close image" }))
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

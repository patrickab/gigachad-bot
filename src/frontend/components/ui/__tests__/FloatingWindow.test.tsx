// What closes a floating window, and what only goes back a page.
import { fireEvent, render, screen } from "@testing-library/react"
import { Package } from "lucide-react"
import { expect, it, vi } from "vitest"
import { FloatingWindow } from "@/components/ui/FloatingWindow"

const backdrop = (name: string) => screen.getByRole("dialog", { name }).parentElement!

it("closes on Escape and on a click beside it, not on one inside", () => {
  const onClose = vi.fn()
  render(<FloatingWindow onClose={onClose} icon={Package} title="Memory"><p>Content</p></FloatingWindow>)

  fireEvent.click(screen.getByText("Content"))
  expect(onClose).not.toHaveBeenCalled()

  fireEvent.keyDown(document.body, { key: "Escape" })
  fireEvent.click(backdrop("Memory"))
  expect(onClose).toHaveBeenCalledTimes(2)
})

it("goes back a page on Escape and by its title, and stays open", () => {
  const onClose = vi.fn()
  const onBack = vi.fn()
  render(<FloatingWindow onClose={onClose} onBack={onBack} icon={Package} title="Memory" page="Topic">Content</FloatingWindow>)

  fireEvent.keyDown(document.body, { key: "Escape" })
  fireEvent.click(screen.getByRole("button", { name: "Back to Memory" }))

  expect(onBack).toHaveBeenCalledTimes(2)
  expect(onClose).not.toHaveBeenCalled()
})

it("stays open on a click beside it when it is not dismissible", () => {
  const onClose = vi.fn()
  render(<FloatingWindow dismissible={false} onClose={onClose} label="Drawing">Content</FloatingWindow>)

  fireEvent.click(backdrop("Drawing"))

  expect(onClose).not.toHaveBeenCalled()
})

// What Escape closes when a StyledSelect is open inside a dialog.
import { fireEvent, render, screen } from "@testing-library/react"
import { Package } from "lucide-react"
import { expect, it, vi } from "vitest"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { StyledSelect } from "@/components/ui/StyledSelect"

it("closes the open select first and its dialog on the second Escape", () => {
  const onClose = vi.fn()
  render(
    <FloatingWindow variant="dialog" onClose={onClose} icon={Package} title="New task">
      <StyledSelect ariaLabel="Model" value="a" onChange={() => {}} options={[{ value: "a", label: "A" }, { value: "b", label: "B" }]} />
    </FloatingWindow>,
  )
  const trigger = screen.getByRole("button", { name: "Model" })
  fireEvent.click(trigger)
  expect(screen.getByRole("listbox")).toBeInTheDocument()

  fireEvent.keyDown(trigger, { key: "Escape" })
  expect(screen.queryByRole("listbox")).not.toBeInTheDocument()
  expect(onClose).not.toHaveBeenCalled()

  fireEvent.keyDown(trigger, { key: "Escape" })
  expect(onClose).toHaveBeenCalledTimes(1)
})

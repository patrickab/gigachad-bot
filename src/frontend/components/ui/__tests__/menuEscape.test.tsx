// Escape with a popover or select open in a dialog closes that one and leaves the dialog.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { Package } from "lucide-react"
import type { ReactNode } from "react"
import { expect, it, vi } from "vitest"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { StyledSelect } from "@/components/ui/StyledSelect"

const entry = <button type="button">Entry</button>

function Menu() {
  return (
    <MenuPopover trigger={(_open, toggle) => <button type="button" onClick={toggle}>Open</button>}>
      {(open) => open && <div>{entry}</div>}
    </MenuPopover>
  )
}

function Pill({ children = entry }: { children?: ReactNode }) {
  const popover = usePillPopover()
  return <PillPopover popover={popover} triggerLabel="Open" triggerContent="Open" label="Entries">{children}</PillPopover>
}

function openInDialog(popover: ReactNode) {
  const onClose = vi.fn()
  render(<FloatingWindow variant="dialog" onClose={onClose} icon={Package} title="New task">{popover}</FloatingWindow>)
  const trigger = screen.getByRole("button", { name: "Open" })
  fireEvent.click(trigger)
  return onClose
}

const select = <StyledSelect key="select" ariaLabel="Open" value="other" onChange={() => {}} options={[{ value: "entry", label: "Entry" }, { value: "other", label: "Other" }]} />
const popovers: [string, ReactNode][] = [["menu", <Menu key="menu" />], ["pill popover", <Pill key="pill" />], ["select", select]]
const targets: [string, () => HTMLElement][] = [
  ["an entry", () => screen.getByText("Entry")],
  ["the page", () => document.body],
]

it.each(popovers.flatMap(([name, popover]) => targets.map(([where, target]) => [name, where, popover, target] as const)))(
  "closes the open %s on Escape at %s and leaves its dialog open",
  async (_name, _where, popover, target) => {
    const onClose = openInDialog(popover)

    fireEvent.keyDown(target(), { key: "Escape" })

    expect(onClose).not.toHaveBeenCalled()
    await waitFor(() => expect(screen.queryByText("Entry")).not.toBeInTheDocument())
  },
)

it("leaves Escape to a field in a pill popover that handles it", () => {
  const cancel = vi.fn()
  const onClose = openInDialog(<Pill><input aria-label="Name" onKeyDown={(event) => { event.stopPropagation(); cancel() }} /></Pill>)

  fireEvent.keyDown(screen.getByRole("textbox", { name: "Name" }), { key: "Escape" })

  expect(cancel).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
  expect(screen.getByRole("dialog", { name: "Entries" })).toBeInTheDocument()
})

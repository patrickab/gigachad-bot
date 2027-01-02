// The action menu opens with the focus on its first row, moves it with the arrow keys and stays inside the window.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { ActionMenu, ActionMenuItem } from "@/components/ui/ActionMenu"

afterEach(() => { vi.restoreAllMocks() })

function openMenu() {
  render(
    <ActionMenu label="Actions" align="left" trigger={(_open, toggle) => <button type="button" onClick={toggle}>Open</button>}>
      {() => <>
        <ActionMenuItem disabled>Unavailable</ActionMenuItem>
        <ActionMenuItem>First</ActionMenuItem>
        <ActionMenuItem disabled>Also unavailable</ActionMenuItem>
        <ActionMenuItem checked>Last</ActionMenuItem>
      </>}
    </ActionMenu>,
  )
  fireEvent.click(screen.getByRole("button", { name: "Open" }))
}

it("moves the focus between the enabled rows, round the ends", () => {
  openMenu()
  expect(screen.getByText("First")).toHaveFocus()

  const focusedAfter = (key: string) => {
    fireEvent.keyDown(document.activeElement!, { key })
    return document.activeElement?.textContent
  }
  expect(["ArrowDown", "ArrowDown", "ArrowUp"].map(focusedAfter)).toEqual(["Last", "First", "Last"])
})

it("moves in from the window's edge", () => {
  const triggerLeft = window.innerWidth - 30
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(200)
  vi.spyOn(HTMLElement.prototype, "offsetParent", "get").mockReturnValue(document.body)
  vi.spyOn(document.body, "getBoundingClientRect").mockReturnValue(new DOMRect(triggerLeft, 0, 30, 30))
  openMenu()

  const menuLeft = triggerLeft + parseFloat(screen.getByRole("menu").style.left)
  expect(menuLeft + 200).toBeLessThan(window.innerWidth)
})

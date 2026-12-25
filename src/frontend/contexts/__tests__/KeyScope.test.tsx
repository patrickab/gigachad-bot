// Which box a key belongs to: the one it was pressed in, or the one used last when nothing has the focus.
import { fireEvent, render, screen } from "@testing-library/react"
import { createPortal } from "react-dom"
import { expect, it } from "vitest"
import { KeyScope, keyScopeOf } from "../KeyScope"

function Page({ hasBox = true }: { hasBox?: boolean }) {
  return (
    <>
      <button>outside</button>
      {hasBox && <KeyScope data-testid="box"><button>inside</button>{createPortal(<button>dialog</button>, document.body)}</KeyScope>}
    </>
  )
}

it("gives the page's keys to the box used last, until something outside is pressed or focused", () => {
  render(<Page />)
  const box = screen.getByTestId("box")
  expect(keyScopeOf(document.body)).toBeNull()

  fireEvent.pointerDown(screen.getByText("inside"))
  expect(keyScopeOf(document.body)).toBe(box)
  fireEvent.pointerDown(document.body)
  expect(keyScopeOf(document.body)).toBeNull()

  screen.getByText("inside").focus()
  expect(keyScopeOf(document.body)).toBe(box)
  screen.getByText("outside").focus()
  expect(keyScopeOf(screen.getByText("outside"))).toBeNull()
})

it("counts a dialog portalled out of the box as the box's", () => {
  render(<Page />)
  screen.getByText("dialog").focus()
  expect(keyScopeOf(screen.getByText("dialog"))).toBe(screen.getByTestId("box"))
})

it("leaves a focused field outside its keys while the box is only pressed, as when its window is moved", () => {
  render(<Page />)
  const outside = screen.getByText("outside")
  screen.getByText("inside").focus()
  outside.focus()
  fireEvent.pointerDown(screen.getByTestId("box"))
  expect(document.activeElement).toBe(outside)
  expect(keyScopeOf(outside)).toBeNull()

  outside.blur()
  expect(keyScopeOf(document.body)).toBe(screen.getByTestId("box"))
})

it("forgets a box that is closed or on a hidden tab", () => {
  const { rerender } = render(<Page />)
  const box = screen.getByTestId("box")
  fireEvent.pointerDown(box)
  box.checkVisibility = () => false
  expect(keyScopeOf(document.body)).toBeNull()
  box.checkVisibility = () => true
  expect(keyScopeOf(document.body)).toBe(box)
  rerender(<Page hasBox={false} />)
  expect(keyScopeOf(document.body)).toBeNull()
})

it("still notices a press outside after another box closed", () => {
  render(<Page />)
  render(<KeyScope />).unmount()
  fireEvent.pointerDown(screen.getByText("inside"))
  fireEvent.pointerDown(document.body)
  expect(keyScopeOf(document.body)).toBeNull()
})

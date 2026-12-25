// Which answer Enter gives in an InlineConfirm, by what has the focus.
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { InlineConfirm } from "@/components/ui/InlineConfirm"

/** Press Enter on the focused element as a browser does: a button is clicked unless the keydown was prevented. */
function pressEnter() {
  const focused = document.activeElement as HTMLElement
  const isDefaultAllowed = fireEvent.keyDown(focused, { key: "Enter" })
  if (isDefaultAllowed && focused instanceof HTMLButtonElement) fireEvent.click(focused)
}

function renderConfirm() {
  const onYes = vi.fn()
  const onNo = vi.fn()
  render(<InlineConfirm question="Delete this task?" onYes={onYes} onNo={onNo} />)
  return { onYes, onNo }
}

it("declines on Enter on No", () => {
  const { onYes, onNo } = renderConfirm()
  screen.getByRole("button", { name: "No" }).focus()
  pressEnter()
  expect(onNo).toHaveBeenCalledTimes(1)
  expect(onYes).not.toHaveBeenCalled()
})

it("confirms once on Enter on Yes", () => {
  const { onYes, onNo } = renderConfirm()
  screen.getByRole("button", { name: "Yes" }).focus()
  pressEnter()
  expect(onYes).toHaveBeenCalledTimes(1)
  expect(onNo).not.toHaveBeenCalled()
})

it("confirms on Enter on the question, which has the focus at first", () => {
  const { onYes, onNo } = renderConfirm()
  expect(screen.getByRole("group", { name: "Delete this task?" })).toHaveFocus()
  pressEnter()
  expect(onYes).toHaveBeenCalledTimes(1)
  expect(onNo).not.toHaveBeenCalled()
})

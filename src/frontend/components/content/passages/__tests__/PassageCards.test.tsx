import { act, fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { AskCard } from "../PassageCards"

it("a question that was not taken goes back into the field", async () => {
  const ask = vi.fn(async () => false)
  render(<AskCard bounds={new DOMRect(0, 0, 10, 10)} quote="They jump" isHidden={false} onClose={() => {}} answer={{ answer: "", isStreaming: false, error: "Not ready", ask, stop: () => {} }} />)
  const field = screen.getByRole("textbox", { name: "Question" })
  fireEvent.change(field, { target: { value: "Why?" } })
  await act(async () => { fireEvent.keyDown(field, { key: "Enter" }) })
  expect(ask).toHaveBeenCalledExactlyOnceWith("Why?")
  expect(field).toHaveValue("Why?")
})

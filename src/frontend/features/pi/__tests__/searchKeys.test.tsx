// Enter, Shift+Enter and Escape drive the thread search hit bar from the page, never from a field or without a search.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { clearThreadSearchHit, focusThreadSearchHit, useThreadSearch } from "../searchFocus"

vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => [] }))

const HITS = [0, 1, 2].map((ordinal) => ({ itemId: "item", ordinal, snippet: "" }))

function Probe() {
  const search = useThreadSearch("thread")
  return <div ref={search?.scrollRef}>{search?.header}<input aria-label="field" /></div>
}

function focusHit(index: number) {
  act(() => focusThreadSearchHit("thread", "query", HITS[index], HITS))
}

const position = () => screen.queryByRole("group", { name: "Search hits" })?.textContent?.replace(/\s/g, "")

afterEach(() => {
  act(() => clearThreadSearchHit())
  cleanup()
})

describe("thread search keys", () => {
  it("steps, steps back and clears from the page body", () => {
    render(<Probe />)
    focusHit(0)
    expect(position()).toBe("1/3")
    expect(fireEvent.keyDown(document.body, { key: "Enter" })).toBe(false)
    expect(position()).toBe("2/3")
    fireEvent.keyDown(document.body, { key: "Enter", shiftKey: true })
    fireEvent.keyDown(document.body, { key: "Enter", shiftKey: true })
    expect(position()).toBe("3/3")
    expect(fireEvent.keyDown(document.body, { key: "Escape" })).toBe(false)
    expect(position()).toBeUndefined()
  })

  it("ignores keys from a text field", () => {
    render(<Probe />)
    focusHit(0)
    expect(fireEvent.keyDown(screen.getByLabelText("field"), { key: "Enter" })).toBe(true)
    fireEvent.keyDown(screen.getByLabelText("field"), { key: "Escape" })
    expect(position()).toBe("1/3")
  })

  it("ignores keys without a search", () => {
    render(<Probe />)
    expect(fireEvent.keyDown(document.body, { key: "Enter" })).toBe(true)
  })
})

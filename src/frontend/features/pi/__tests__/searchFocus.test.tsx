// Enter, Shift+Enter and Escape drive the thread search hit bar from the page, never from a field or without a search;
// stepping wraps over the hits of the thread's turns.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react"
import type { ThreadItem } from "@/lib/client"
import {
  clearThreadSearchHit, focusThreadSearchHit, locateThreadHit, stepThreadSearchHit, useThreadSearch, useThreadSearchFocus, type ThreadSearchHit,
} from "../searchFocus"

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

describe("stepping the thread's search hits", () => {
  const user = (itemId: string, text: string): ThreadItem => ({ kind: "user", itemId, text, images: [], contextLabels: [] })
  const assistant = (itemId: string, text: string): ThreadItem => ({ kind: "assistant", itemId, text })

  // Two turns: "u1" holds two hits of "frog" (one in its prompt, one in its answer), "u2" one
  const ITEMS: ThreadItem[] = [
    user("u1", "a Frog"),
    assistant("a1", "the frog jumps"),
    user("u2", "no animals"),
    assistant("a2", "FROG again"),
  ]
  const FROG_HITS: ThreadSearchHit[] = [
    { itemId: "u1", ordinal: 0, snippet: "" },
    { itemId: "a1", ordinal: 0, snippet: "" },
    { itemId: "a2", ordinal: 0, snippet: "" },
  ]

  it("wraps both ways, lands on each hit's turn, and clear drops the focus", () => {
    const { result } = renderHook(() => useThreadSearchFocus("t1"))
    act(() => focusThreadSearchHit("t1", "frog", FROG_HITS[0], FROG_HITS))
    const shownTurn = () => {
      const focus = result.current!
      return locateThreadHit(ITEMS, focus.hits[focus.index], focus.query)
    }
    expect(shownTurn()).toEqual({ turnKey: "u1", ordinal: 0 })

    act(() => stepThreadSearchHit(1))
    expect(shownTurn()).toEqual({ turnKey: "u1", ordinal: 1 })
    act(() => stepThreadSearchHit(1))
    expect(shownTurn()).toEqual({ turnKey: "u2", ordinal: 0 })
    act(() => stepThreadSearchHit(1))
    expect(shownTurn()).toEqual({ turnKey: "u1", ordinal: 0 })
    act(() => stepThreadSearchHit(-1))
    expect(shownTurn()).toEqual({ turnKey: "u2", ordinal: 0 })

    act(() => clearThreadSearchHit())
    expect(result.current).toBeNull()
  })

  it("jumps anew on every step", () => {
    const { result } = renderHook(() => useThreadSearchFocus("t1"))
    act(() => focusThreadSearchHit("t1", "frog", FROG_HITS[0], FROG_HITS))
    const before = result.current!.seq
    act(() => stepThreadSearchHit(1))
    expect(result.current!.seq).toBeGreaterThan(before)
  })
})

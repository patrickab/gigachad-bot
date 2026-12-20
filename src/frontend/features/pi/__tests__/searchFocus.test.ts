import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import type { ThreadItem } from "@/features/threads/types"
import { clearThreadSearchHit, focusThreadSearchHit, locateThreadHit, stepThreadSearchHit, useThreadSearchFocus, type ThreadSearchHit } from "../searchFocus"

const user = (itemId: string, text: string): ThreadItem => ({ kind: "user", itemId, text, images: [], contextLabels: [] })
const assistant = (itemId: string, text: string): ThreadItem => ({ kind: "assistant", itemId, text })

// Two turns: "u1" holds two hits of "frog" (one in its prompt, one in its answer), "u2" one
const ITEMS: ThreadItem[] = [
  user("u1", "a Frog"),
  assistant("a1", "the frog jumps"),
  user("u2", "no animals"),
  assistant("a2", "FROG again"),
]
const HITS: ThreadSearchHit[] = [
  { itemId: "u1", ordinal: 0, snippet: "" },
  { itemId: "a1", ordinal: 0, snippet: "" },
  { itemId: "a2", ordinal: 0, snippet: "" },
]

afterEach(() => {
  act(() => clearThreadSearchHit())
  cleanup()
})

describe("stepping the thread's search hits", () => {
  it("wraps both ways, lands on each hit's turn, and clear drops the focus", () => {
    const { result } = renderHook(() => useThreadSearchFocus("t1"))
    act(() => focusThreadSearchHit("t1", "frog", HITS[0], HITS))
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
    act(() => focusThreadSearchHit("t1", "frog", HITS[0], HITS))
    const before = result.current!.seq
    act(() => stepThreadSearchHit(1))
    expect(result.current!.seq).toBeGreaterThan(before)
  })
})

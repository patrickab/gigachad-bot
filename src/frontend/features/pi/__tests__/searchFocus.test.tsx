// Enter, Shift+Enter and Escape drive the thread search hit bar from the page, never from a field or without a search;
// stepping wraps over the hits of the thread's turns. In a loaded transcript one picked hit steps through every shown match,
// and a pick the transcript does not show scrolls to its turn.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react"
import type { ThreadItem } from "@/lib/client"
import {
  clearThreadSearchHit, focusThreadSearchHit, locateThreadHit, stepThreadSearchHit, useThreadSearch, useThreadSearchFocus, type ThreadSearchHit,
} from "../searchFocus"
import { ThreadTranscript } from "../ThreadTranscript"

const live = vi.hoisted(() => ({ items: [] as unknown[] }))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => live.items }))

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
  live.items = []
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

describe("searching a loaded transcript", () => {
  const user = (itemId: string, text: string): ThreadItem => ({ kind: "user", itemId, text, images: [], contextLabels: [] })
  const assistant = (itemId: string, text: string): ThreadItem => ({ kind: "assistant", itemId, text })
  const skillPrompt = (itemId: string, body: string, text: string) =>
    user(itemId, `<skill name="x" location="/s/SKILL.md">\n${body}\n</skill>\n\n${text}`)

  // Shown: one match in "u1", two in "a1", one in "a3"; hidden: two in the skill file of "u2", one in the link target of "a4"
  const ITEMS: ThreadItem[] = [
    user("u1", "a frog"),
    assistant("a1", "the frog sees a Frog"),
    skillPrompt("u2", "frog habitats, frog food", "do it"),
    assistant("a2", "done"),
    skillPrompt("u3", "no animals", "go on"),
    assistant("a3", "frog again"),
  ]
  const LINK_ITEMS: ThreadItem[] = [user("u4", "where"), assistant("a4", "see [this page](https://example.com/frog)"), user("u5", "thanks")]

  /** What was scrolled into view, in order. */
  let scrolled: Element[] = []
  beforeEach(() => {
    scrolled = []
    Element.prototype.scrollIntoView = function (this: Element) { scrolled.push(this) }
    Element.prototype.scrollTo = () => {}
    Range.prototype.getBoundingClientRect = () => new DOMRect()
  })
  afterEach(() => {
    Reflect.deleteProperty(Element.prototype, "scrollIntoView")
    Reflect.deleteProperty(Element.prototype, "scrollTo")
    Reflect.deleteProperty(Range.prototype, "getBoundingClientRect")
  })

  function Thread() {
    const search = useThreadSearch("thread")
    return (
      <ThreadTranscript
        transcript={{ items: live.items as ThreadItem[], streaming: null, status: "idle", dialog: null }}
        fileLinks={{ base: "/repo", open: () => {} }}
        search={search}
      />
    )
  }

  const pick = (itemId: string) => act(() => focusThreadSearchHit("thread", "frog", { itemId, ordinal: 0, snippet: "" }))
  const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
  const lastScrolledTurn = () => scrolled.at(-1)?.closest("[data-turn-key]")?.getAttribute("data-turn-key")

  it("steps from one picked hit through every shown match, wrapping", () => {
    live.items = ITEMS
    render(<Thread />)
    pick("u1")
    const visited = [[position(), lastScrolledTurn()]]
    for (let count = 0; count < 4; count += 1) {
      press("Next hit")
      visited.push([position(), lastScrolledTurn()])
    }
    expect(visited).toEqual([["1/4", "u1"], ["2/4", "u1"], ["3/4", "u1"], ["4/4", "u3"], ["1/4", "u1"]])
    press("Previous hit")
    expect(position()).toBe("4/4")
  })

  it("scrolls to the turn of a pick inside a skill file and steps on from there", () => {
    live.items = ITEMS
    render(<Thread />)
    pick("u2")
    expect([position(), lastScrolledTurn()]).toEqual(["–/4", "u2"])
    press("Next hit")
    expect([position(), lastScrolledTurn()]).toEqual(["4/4", "u3"])
    pick("u2")
    press("Previous hit")
    expect([position(), lastScrolledTurn()]).toEqual(["3/4", "u1"])
  })

  it("does not shift the matches after a skill file in the same turn", () => {
    const items = [skillPrompt("u1", "frog frog", "a frog"), assistant("a1", "one frog")]
    expect(locateThreadHit(items, { itemId: "u1", ordinal: 2, snippet: "" }, "frog")).toEqual({ turnKey: "u1", ordinal: 0 })
    expect(locateThreadHit(items, { itemId: "a1", ordinal: 0, snippet: "" }, "frog")).toEqual({ turnKey: "u1", ordinal: 1 })
  })

  it("scrolls to the turn of a match in a link target", () => {
    live.items = LINK_ITEMS
    render(<Thread />)
    pick("a4")
    expect(lastScrolledTurn()).toBe("u4")
  })

  it("scrolls to a hidden pick once the thread's items arrive", () => {
    const { rerender } = render(<Thread />)
    pick("u2")
    expect(scrolled).toEqual([])
    live.items = ITEMS
    rerender(<Thread />)
    expect([position(), lastScrolledTurn()]).toEqual(["–/4", "u2"])
  })
})

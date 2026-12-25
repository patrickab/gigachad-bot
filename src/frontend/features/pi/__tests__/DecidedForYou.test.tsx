// Tests of the "Decided for you" list: one line per entry with and without an alternative, and an overrule posting the entry's
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
// id, correction and decider, after which the re-read entry shows overruled with its delivery state. Hidden, nothing is read.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
=======
// id, correction and decider, after which the re-read entry shows overruled with its delivery state. Nothing is read while the
// list, its app tab or the page is hidden.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
import type { DecidedEntry, Overrule } from "@/lib/domain/decisions"

const api = vi.hoisted(() => ({ listDecided: vi.fn(), overruleDecided: vi.fn() }))
vi.mock("@/lib/client/api", () => ({ ...api, ApiError: class extends Error {} }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { DecidedForYouList, useDecidedForYou } from "../DecidedForYou"

const DECIDER = { session: "s1", wave: "w1", task: null }
const WITH_ALTERNATIVE: DecidedEntry = {
  id: "recorded:1", at: new Date().toISOString(), what: "Store in PostgreSQL", alternative: "SQLite",
  decidedBy: "orchestrator", decider: DECIDER, overrule: null,
}
const WITHOUT_ALTERNATIVE: DecidedEntry = {
  id: "factory:k2", at: new Date().toISOString(), what: "Plan: split the task", alternative: null,
  decidedBy: "supervisor", decider: { session: "s1", wave: null, task: null }, overrule: null,
}

function Decided({ isShown = true }: { isShown?: boolean }) {
  const { entries, readError, refresh } = useDecidedForYou("s1", isShown)
  return <DecidedForYouList entries={entries} readError={readError} onOverruled={refresh} />
}

const rowOf = (what: string) => screen.getByText(what).closest("li") as HTMLElement

interface Visibility { isShown: boolean; isTabActive: boolean; isPageVisible: boolean }

const SHOWN: Visibility = { isShown: true, isTabActive: true, isPageVisible: true }

function DecidedInTab({ isShown, isTabActive }: Visibility) {
  return (
    <TabContext.Provider value={{ tab: { id: "tab-1" }, isActive: isTabActive } as TabContextValue}>
      <Decided isShown={isShown} />
    </TabContext.Provider>
  )
}

const setPageVisible = (isPageVisible: boolean) => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(isPageVisible ? "visible" : "hidden")
  vi.spyOn(document, "hidden", "get").mockReturnValue(!isPageVisible)
  document.dispatchEvent(new Event("visibilitychange"))
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  api.listDecided.mockReset()
  api.overruleDecided.mockReset()
})

describe("DecidedForYou", () => {
  it("is not read while its view is hidden, and at once when it shows again", async () => {
    vi.useFakeTimers()
    api.listDecided.mockResolvedValue([])
    const view = renderHook(({ isShown }) => useDecidedForYou("s1", isShown), { initialProps: { isShown: true } })
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })

    view.rerender({ isShown: false })
    api.listDecided.mockClear()
    await act(async () => { await vi.advanceTimersByTimeAsync(3_600_000) })
    expect(api.listDecided).not.toHaveBeenCalled()

    await act(async () => { view.rerender({ isShown: true }) })
    expect(api.listDecided).toHaveBeenCalledTimes(1)
    vi.useRealTimers()
  })

  it("shows each entry on one line, its alternative only when it has one", async () => {
    api.listDecided.mockResolvedValue([WITH_ALTERNATIVE, WITHOUT_ALTERNATIVE])
    render(<Decided />)

    await screen.findByText("Store in PostgreSQL")
    expect(api.listDecided).toHaveBeenCalledWith("s1")
    expect(rowOf("Store in PostgreSQL")).toHaveTextContent("instead of SQLite")
    expect(rowOf("Store in PostgreSQL")).toHaveTextContent("orchestrator")
    expect(rowOf("Plan: split the task")).not.toHaveTextContent("instead of")
    expect(rowOf("Plan: split the task")).toHaveTextContent("supervisor")
  })

  it.each<[string, Partial<Visibility>]>([
    ["the list is hidden", { isShown: false }],
    ["another app tab is in front", { isTabActive: false }],
    ["the page is hidden", { isPageVisible: false }],
  ])("reads nothing while %s, and at once when shown again, keeping the entries", async (_name, hidden) => {
    vi.useFakeTimers()
    api.listDecided.mockResolvedValue([WITH_ALTERNATIVE])
    const { rerender } = render(<DecidedInTab {...SHOWN} />)
    const show = async (visibility: Visibility) => act(async () => {
      setPageVisible(visibility.isPageVisible)
      rerender(<DecidedInTab {...visibility} />)
    })
    await act(async () => {})

    await show({ ...SHOWN, ...hidden })
    await act(() => vi.advanceTimersByTimeAsync(120_000))
    expect(api.listDecided).toHaveBeenCalledTimes(1)
    expect(screen.getByText("Store in PostgreSQL")).toBeInTheDocument()

    await show(SHOWN)
    expect(api.listDecided).toHaveBeenCalledTimes(2)
  })

  it("shows a failed read's error", async () => {
    api.listDecided.mockRejectedValue(new Error("backend down"))
    render(<Decided />)
    expect(await screen.findByRole("alert")).toHaveTextContent("backend down")
  })

  it.each<[Overrule, string]>([
    [{ correction: "Use SQLite", at: "", delivery: "sent", deliveryError: null }, "Delivery sent"],
    [{ correction: "Use SQLite", at: "", delivery: "pending", deliveryError: null }, "Delivery pending"],
    [{ correction: "Use SQLite", at: "", delivery: "failed", deliveryError: "wave closed" }, "Delivery failed: wave closed"],
  ])("overrules an entry with its id and decider, then shows it overruled (%#)", async (overrule, deliveryText) => {
    const overruled = { ...WITH_ALTERNATIVE, overrule }
    api.listDecided.mockResolvedValueOnce([WITH_ALTERNATIVE]).mockResolvedValue([overruled])
    api.overruleDecided.mockResolvedValue(overruled)
    render(<Decided />)

    await screen.findByText("Store in PostgreSQL")
    fireEvent.click(within(rowOf("Store in PostgreSQL")).getByRole("button", { name: "Overrule" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Correction" }), { target: { value: " Use SQLite " } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => expect(rowOf("Store in PostgreSQL")).toHaveTextContent("Overruled: Use SQLite"))
    expect(api.overruleDecided).toHaveBeenCalledWith({ id: "recorded:1", correction: "Use SQLite", decider: DECIDER })
    expect(rowOf("Store in PostgreSQL")).toHaveTextContent(deliveryText)
    expect(screen.queryByRole("button", { name: "Overrule" })).toBeNull()
  })
})

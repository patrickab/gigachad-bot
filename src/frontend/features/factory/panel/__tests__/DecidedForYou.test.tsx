import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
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

const IDLE_MS = 5 * 60_000
const PAST_REST_MS = 5_000
const LONGEST_BACKOFF_MS = 3_000
const IDLE_CLOSE_MS = 2_000
const DECISIONS_NOTICE = { type: "factory_changed", topics: ["decisions"] }
const DECIDED_CHANGED = { type: "decided_changed" }

class FakeSocket {
  static instances: FakeSocket[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: (() => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.instances.push(this)
  }

  send() {}
  close() {}
}

type SocketName = "factory" | "threads"

const socketOf = (name: SocketName) => FakeSocket.instances.findLast(({ url }) => url.includes(`/${name}/`))!
const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })

async function announce(name: SocketName, frame: object) {
  act(() => { socketOf(name).onmessage?.({ data: JSON.stringify(frame) }) })
  await pass(0)
}

/** A shown list on open sockets, its first reads done and forgotten. */
async function mountShownList() {
  const view = render(<DecidedInTab {...SHOWN} />)
  await pass(0)
  act(() => {
    socketOf("factory").onopen?.()
    socketOf("threads").onopen?.()
  })
  await pass(PAST_REST_MS)
  api.listDecided.mockClear()
  return view
}

const setPageVisible = (isPageVisible: boolean) => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(isPageVisible ? "visible" : "hidden")
  vi.spyOn(document, "hidden", "get").mockReturnValue(!isPageVisible)
  document.dispatchEvent(new Event("visibilitychange"))
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  vi.stubGlobal("WebSocket", FakeSocket)
  FakeSocket.instances = []
  api.listDecided.mockReset().mockResolvedValue([WITH_ALTERNATIVE])
  api.overruleDecided.mockReset()
})

afterEach(async () => {
  cleanup()
  await pass(IDLE_CLOSE_MS)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe("DecidedForYou", () => {
  it("reads once on showing, and not again while nothing is announced", async () => {
    render(<Decided />)
    await pass(IDLE_MS)
    expect(api.listDecided).toHaveBeenCalledTimes(1)
  })

  it.each<[string, boolean, number]>([
    ["during", false, 1],
    ["after", true, 2],
  ])("on the thread socket's first open %s the read of showing reads %s → %i times", async (_when, isReadDone, readCount) => {
    let finishRead = () => {}
    api.listDecided.mockReturnValueOnce(new Promise((resolve) => { finishRead = () => resolve([]) }))
    render(<Decided />)
    await pass(0)
    if (isReadDone) await act(async () => finishRead())
    act(() => { socketOf("threads").onopen?.() })
    await act(async () => finishRead())
    await pass(IDLE_MS)
    expect(api.listDecided).toHaveBeenCalledTimes(readCount)
  })

  it.each<[string, SocketName, object, number]>([
    ["a decisions notice", "factory", DECISIONS_NOTICE, 1],
    ["decided_changed", "threads", DECIDED_CHANGED, 1],
    ["a notice of another topic", "factory", { type: "factory_changed", topics: ["release"] }, 0],
    ["asks_changed", "threads", { type: "asks_changed" }, 0],
  ])("on %s reads %i times", async (_name, socket, frame, readCount) => {
    await mountShownList()
    await announce(socket, frame)
    await pass(IDLE_MS)
    expect(api.listDecided).toHaveBeenCalledTimes(readCount)
  })

  it.each<SocketName>(["factory", "threads"])("reads once after the %s socket reopened", async (name) => {
    await mountShownList()
    act(() => { socketOf(name).onclose?.() })
    await pass(LONGEST_BACKOFF_MS)
    act(() => { socketOf(name).onopen?.() })
    await pass(IDLE_MS)
    expect(api.listDecided).toHaveBeenCalledTimes(1)
  })

  it("runs announcements arriving during a read as one more read after it", async () => {
    await mountShownList()
    let finishRead = () => {}
    api.listDecided.mockReturnValueOnce(new Promise((resolve) => { finishRead = () => resolve([]) }))
    await announce("threads", DECIDED_CHANGED)
    await announce("threads", DECIDED_CHANGED)
    await announce("factory", DECISIONS_NOTICE)
    expect(api.listDecided).toHaveBeenCalledTimes(1)

    await act(async () => finishRead())
    await pass(IDLE_MS)
    expect(api.listDecided).toHaveBeenCalledTimes(2)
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
    const { rerender } = await mountShownList()
    const show = async (visibility: Visibility) => act(async () => {
      setPageVisible(visibility.isPageVisible)
      rerender(<DecidedInTab {...visibility} />)
    })

    await show({ ...SHOWN, ...hidden })
    await announce("threads", DECIDED_CHANGED)
    await announce("factory", DECISIONS_NOTICE)
    await pass(IDLE_MS)
    expect(api.listDecided).not.toHaveBeenCalled()
    expect(screen.getByText("Store in PostgreSQL")).toBeInTheDocument()

    await show(SHOWN)
    expect(api.listDecided).toHaveBeenCalledTimes(1)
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

  it.each<[string, (field: HTMLElement) => void]>([
    ["Enter", (field) => fireEvent.keyDown(field, { key: "Enter" })],
    ["the button", () => fireEvent.click(screen.getByRole("button", { name: "Send" }))],
  ])("sends a correction once by %s, and shows a failure's reason beside the kept draft", async (_name, send) => {
    let failOverrule = () => {}
    api.overruleDecided.mockReturnValue(new Promise((_resolve, reject) => { failOverrule = () => reject(new Error("wave closed")) }))
    render(<Decided />)
    fireEvent.click(await screen.findByRole("button", { name: "Overrule" }))
    const field = screen.getByRole("textbox", { name: "Correction" })
    fireEvent.change(field, { target: { value: "Use SQLite" } })

    send(field)
    send(field)
    expect(api.overruleDecided).toHaveBeenCalledTimes(1)

    await act(async () => failOverrule())
    expect(screen.getByRole("alert")).toHaveTextContent("wave closed")
    expect(field).toHaveValue("Use SQLite")
  })
})

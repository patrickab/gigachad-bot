import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { StrictMode, useEffect, useState } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { CommandPicker, useReportPreview } from "@/components/ui/CommandPicker"
import { turnRecordingOn } from "@/lib/perf/recording"
import { takeRecords } from "@/lib/perf/records"

const LOAD_MS = 100
const STEP_MS = 10

beforeEach(() => {
  vi.useFakeTimers()
  turnRecordingOn()
})

afterEach(() => {
  cleanup()
  takeRecords()
  vi.useRealTimers()
})

/** The names recorded since the last call. */
const newRecords = () => takeRecords().map((record) => record.name)

/** Let `ms` pass in steps: React commits and runs effects only as an `act` ends. */
async function wait(ms: number) {
  for (let passedMs = 0; passedMs < ms; passedMs += STEP_MS) await act(() => vi.advanceTimersByTimeAsync(STEP_MS))
}

/** True once `delayMs` have passed since mounting, at once for 0. */
function useArrived(delayMs: number): boolean {
  const [hasArrived, setArrived] = useState(delayMs === 0)
  useEffect(() => {
    const timer = setTimeout(() => setArrived(true), delayMs)
    return () => clearTimeout(timer)
  }, [delayMs])
  return hasArrived
}

function Preview({ item, loadMs }: { item: string; loadMs: number }) {
  const hasContent = useArrived(loadMs)
  useReportPreview(hasContent)
  return <p>{hasContent ? `content of ${item}` : "…"}</p>
}

function Picker({ previewLoadMs = LOAD_MS }: { previewLoadMs?: number }) {
  const [rows, setRows] = useState<string[]>([])
  useEffect(() => {
    const timer = setTimeout(() => setRows(["alpha", "beta"]), LOAD_MS)
    return () => clearTimeout(timer)
  }, [])
  return <CommandPicker<string>
    kind="chats"
    triggerLabel="Open"
    triggerContent="Open"
    label="Chats"
    searchPlaceholder="Search"
    groups={[{ key: "rows", items: rows }]}
    itemKey={(row) => row}
    renderItem={(row) => row}
    renderPreview={(row) => <Preview item={row} loadMs={previewLoadMs} />}
    onPick={() => true}
  />
}

const toggle = () => fireEvent.click(screen.getByRole("button", { name: "Open" }))

it("records rows that arrive late and the preview's content once per opening", async () => {
  render(<Picker />)
  toggle()
  await wait(LOAD_MS / 2)
  expect(newRecords()).toEqual([])

  await wait(LOAD_MS)
  expect(newRecords()).toEqual(["picker_chats.shown"])

  await wait(LOAD_MS)
  expect(newRecords()).toEqual(["picker_chats.preview"])

  fireEvent.keyDown(screen.getByRole("combobox"), { key: "ArrowDown" })
  await wait(2 * LOAD_MS)
  expect(newRecords()).toEqual([])
})

it("records the rows before a preview that has its content at once", async () => {
  render(<Picker previewLoadMs={0} />)
  toggle()
  await wait(3 * LOAD_MS)
  expect(newRecords()).toEqual(["picker_chats.shown", "picker_chats.preview"])
})

it("records rows without a preview that are there at once, also when React repeats the effects", async () => {
  render(<StrictMode><CommandPicker<string>
    kind="tabs"
    triggerLabel="Open"
    triggerContent="Open"
    label="Tabs"
    searchPlaceholder="Search"
    groups={[{ key: "rows", items: ["alpha"] }]}
    itemKey={(row) => row}
    renderItem={(row) => row}
    onPick={() => true}
  /></StrictMode>)
  toggle()
  await wait(LOAD_MS)
  expect(newRecords()).toEqual(["picker_tabs.shown"])
})

/** A picker whose search of every query fails after `LOAD_MS`. */
function FailingSearchPicker() {
  const [query, setQuery] = useState("")
  const [failedQuery, setFailedQuery] = useState("")
  useEffect(() => {
    const timer = setTimeout(() => setFailedQuery(query), LOAD_MS)
    return () => clearTimeout(timer)
  }, [query])
  const hasFailed = query !== "" && failedQuery === query
  return <CommandPicker<string>
    kind="chats"
    triggerLabel="Open"
    triggerContent="Open"
    label="Chats"
    searchPlaceholder="Search"
    groups={[{ key: "rows", items: ["alpha"] }]}
    itemKey={(row) => row}
    renderItem={(row) => row}
    onPick={() => true}
    query={query}
    onQueryChange={setQuery}
    rowState={hasFailed ? "failed" : query !== "" ? "loading" : "complete"}
  />
}

it("records no results for a search that failed", async () => {
  render(<FailingSearchPicker />)
  toggle()
  await wait(LOAD_MS)
  newRecords()
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "al" } })
  await wait(2 * LOAD_MS)
  expect(newRecords()).toEqual([])
})

it.each([
  { rowState: "complete", recorded: [] },
  { rowState: "unknown", recorded: ["picker_tabs.shown"] },
] as const)("records an opening whose first rows come after a $rowState empty list as $recorded", async ({ rowState, recorded }) => {
  const picker = (rows: string[]) => <CommandPicker<string>
    kind="tabs"
    triggerLabel="Open"
    triggerContent="Open"
    label="Tabs"
    searchPlaceholder="Search"
    groups={[{ key: "rows", items: rows }]}
    itemKey={(row) => row}
    renderItem={(row) => row}
    onPick={() => true}
    rowState={rowState}
  />
  const { rerender } = render(picker([]))
  toggle()
  await wait(LOAD_MS)
  rerender(picker(["alpha"]))
  await wait(LOAD_MS)
  expect(newRecords()).toEqual(recorded)
})

it("records the results of a search once they are complete", async () => {
  const picker = (query: string, rowState: "loading" | "complete") => <CommandPicker<string>
    kind="chats"
    triggerLabel="Open"
    triggerContent="Open"
    label="Chats"
    searchPlaceholder="Search"
    groups={[{ key: "rows", items: ["alpha"] }]}
    itemKey={(row) => row}
    renderItem={(row) => row}
    onPick={() => true}
    query={query}
    onQueryChange={() => {}}
    rowState={rowState}
  />
  const { rerender } = render(picker("", "complete"))
  toggle()
  await wait(LOAD_MS)
  newRecords()
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "al" } })
  rerender(picker("al", "loading"))
  await wait(LOAD_MS)
  expect(newRecords()).toEqual([])
  rerender(picker("al", "complete"))
  await wait(LOAD_MS)
  expect(newRecords()).toEqual(["search_chats.results"])
})

it("records nothing for a picker closed before its rows", async () => {
  render(<Picker />)
  toggle()
  await wait(LOAD_MS / 2)
  toggle()
  await wait(3 * LOAD_MS)
  expect(newRecords()).toEqual([])
})

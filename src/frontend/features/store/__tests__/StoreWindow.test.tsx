// The store window's guarantees to its tabs, with fake tabs: searching, sorting, repeating a search and keeping each tab's state.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { Box } from "lucide-react"
import { describe, expect, it, vi } from "vitest"
import type { StoreEntry, StorePage, StoreRequest, StoreTab } from "../defineStoreTab"
import { StoreWindow } from "../StoreWindow"

const entry = (id: string, state: StoreEntry["state"] = "available"): StoreEntry => ({ id, name: id, description: "", source: null, state })
const page = (ids: string[], nextCursor: string | null = null): StorePage => ({ entries: ids.map((id) => entry(id)), nextCursor })

function Detail({ entry: shown, onChanged }: { entry: StoreEntry; onChanged: () => void }) {
  return <><p>{`Detail of ${shown.name}: ${shown.state}`}</p><button onClick={onChanged}>Change</button></>
}

function fakeTab(label: string, search: StoreTab["search"], more: Partial<StoreTab> = {}): StoreTab {
  return { id: label.toLowerCase(), label, icon: Box, search, Detail, ...more }
}

const byName = { value: "name", label: "Name", compare: (first: StoreEntry, second: StoreEntry) => first.name.localeCompare(second.name) }
const SORTS = [{ value: "relevance", label: "Relevance" }, byName]

const listed = () => screen.queryAllByRole("option").map((option) => option.textContent)
const type = (label: string, text: string) => fireEvent.change(screen.getByLabelText(`Search ${label}`), { target: { value: text } })
const openStore = (...tabs: StoreTab[]) => render(<StoreWindow tabs={tabs} onClose={() => {}} />)

function sortByName() {
  fireEvent.click(screen.getByRole("button", { name: "Sort" }))
  fireEvent.click(within(screen.getByRole("listbox", { name: "Sort" })).getByText("Name"))
}

describe("StoreWindow", () => {
  it("aborts an outdated search and ignores its late answer", async () => {
    const requests: StoreRequest[] = []
    const answers: ((answer: StorePage) => void)[] = []
    openStore(fakeTab("Fruit", (request) => {
      requests.push(request)
      return new Promise((resolve) => answers.push(resolve))
    }))
    type("Fruit", " kiwi ")
    await waitFor(() => expect(requests).toHaveLength(2))

    await act(async () => answers[1](page(["kiwi"])))
    await act(async () => answers[0](page(["apple"])))

    expect(requests.map(({ query }) => query)).toEqual(["", "kiwi"])
    expect(requests.map(({ signal }) => signal.aborted)).toEqual([true, false])
    expect(listed()).toEqual(["kiwi"])
  })

  it("sorts the entries of all loaded pages together without a new search", async () => {
    const search = vi.fn(async ({ cursor }: StoreRequest) => cursor ? page(["b", "a"]) : page(["d", "c"], "2"))
    openStore(fakeTab("Fruit", search, { sorts: SORTS }))
    fireEvent.click(await screen.findByText("Load more"))
    await waitFor(() => expect(listed()).toEqual(["d", "c", "b", "a"]))

    sortByName()

    expect(listed()).toEqual(["a", "b", "c", "d"])
    expect(search).toHaveBeenCalledTimes(2)
  })

  it("keeps loaded pages and selection after a change and shows the new states", async () => {
    let isInstalled = false
    const withState = (ids: string[], nextCursor: string | null): StorePage => ({ entries: ids.map((id) => entry(id, id === "c" && isInstalled ? "installed" : "available")), nextCursor })
    openStore(fakeTab("Fruit", async ({ cursor }) => cursor ? withState(["c", "d"], null) : withState(["a", "b"], "2")))
    fireEvent.click(await screen.findByText("Load more"))
    fireEvent.click(await screen.findByRole("option", { name: "c" }))

    isInstalled = true
    fireEvent.click(screen.getByText("Change"))

    expect(await screen.findByText("Detail of c: installed")).toBeInTheDocument()
    expect(screen.getAllByRole("option")).toHaveLength(4)
    expect(screen.getAllByLabelText("Installed")).toHaveLength(1)
  })

  it("keeps the first entry selected after a change even when it moves", async () => {
    let ids = ["a", "b"]
    openStore(fakeTab("Fruit", async () => page(ids)))
    await screen.findByText("Detail of a: available")

    ids = ["b", "a"]
    fireEvent.click(screen.getByText("Change"))

    await waitFor(() => expect(listed()).toEqual(["b", "a"]))
    expect(screen.getByText("Detail of a: available")).toBeInTheDocument()
  })

  it("repeats the search shown now when the change of an earlier search's entry ends late", async () => {
    const queries: string[] = []
    let endChange = () => {}
    const LateDetail = ({ onChanged }: { onChanged: () => void }) => <button onClick={() => { endChange = onChanged }}>Change</button>
    openStore(fakeTab("Fruit", async ({ query }) => { queries.push(query); return page([query || "all"]) }, { Detail: LateDetail }))
    fireEvent.click(await screen.findByText("Change"))
    type("Fruit", "kiwi")
    await screen.findByRole("option", { name: "kiwi" })

    await act(async () => endChange())

    expect(queries).toEqual(["", "kiwi", "kiwi"])
  })

  it("keeps the loaded entries when loading more fails, and loads on after a retry", async () => {
    let isBroken = true
    openStore(fakeTab("Fruit", async ({ cursor }) => {
      if (!cursor) return page(["a"], "2")
      if (isBroken) throw new Error("No second page")
      return page(["b"])
    }))
    fireEvent.click(await screen.findByText("Load more"))
    expect(await screen.findByRole("alert")).toHaveTextContent("No second page")
    expect(listed()).toEqual(["a"])

    isBroken = false
    fireEvent.click(screen.getByText("Try again"))

    await waitFor(() => expect(listed()).toEqual(["a", "b"]))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("shows a failing tab's error while the other tab works", async () => {
    openStore(fakeTab("Broken", async () => { throw new Error("Registry is down") }), fakeTab("Fruit", async () => page(["apple"])))
    expect(await screen.findByRole("alert")).toHaveTextContent("Registry is down")

    fireEvent.click(screen.getByRole("tab", { name: "Fruit" }))

    expect(await screen.findByText("Detail of apple: available")).toBeInTheDocument()
  })

  it("keeps each tab's text, sort and selection while another one shows", async () => {
    const search = vi.fn(async () => page(["b", "c", "a"]))
    openStore(fakeTab("Fruit", search, { sorts: SORTS }), fakeTab("Tools", async () => page(["saw"])))
    type("Fruit", "x")
    await waitFor(() => expect(search).toHaveBeenLastCalledWith(expect.objectContaining({ query: "x" })))
    fireEvent.click(await screen.findByRole("option", { name: "c" }))
    sortByName()

    fireEvent.click(screen.getByRole("tab", { name: "Tools" }))
    await screen.findByText("Detail of saw: available")
    expect(screen.getByLabelText("Search Tools")).toHaveValue("")
    fireEvent.click(screen.getByRole("tab", { name: "Fruit" }))

    const fruit = within(screen.getByRole("listbox", { name: "Fruit" }))
    expect(screen.getByLabelText("Search Fruit")).toHaveValue("x")
    expect(fruit.getAllByRole("option").map((option) => option.textContent)).toEqual(["a", "b", "c"])
    expect(fruit.getByRole("option", { selected: true })).toHaveTextContent("c")
    expect(screen.getByText("Detail of c: available")).toBeInTheDocument()
  })

  it("shows no tab bar for a single tab but says what it lists", async () => {
    openStore(fakeTab("Fruit", async () => page(["apple"])))

    await screen.findByRole("option", { name: "apple" })
    expect(screen.queryByRole("tablist")).toBeNull()
    expect(screen.getByRole("dialog", { name: "Store: Fruit" })).toBeInTheDocument()
  })

  it("moves the selection with the arrow keys, entered from the search field", async () => {
    openStore(fakeTab("Fruit", async () => page(["a", "b"])))
    await screen.findByText("Detail of a: available")

    fireEvent.keyDown(screen.getByLabelText("Search Fruit"), { key: "ArrowDown" })
    fireEvent.keyDown(document.activeElement!, { key: "ArrowDown" })

    expect(screen.getByRole("option", { name: "b" })).toHaveFocus()
    expect(screen.getByText("Detail of b: available")).toBeInTheDocument()
  })
})

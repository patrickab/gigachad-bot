// The store's Agents, Skills and Connectors tabs against a fake library: filter and notice, what each state offers, removal,
// failures, renewing the composer's agents, sign-in and adding a connector by its address.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { StoreItem, StoreItemDetail, StoreItemIdentity } from "@/lib/client"

const api = vi.hoisted(() => ({
  fetchStoreItems: vi.fn(),
  fetchStoreItem: vi.fn(),
  installStoreItem: vi.fn(),
  installConnectorAt: vi.fn(),
  removeStoreItem: vi.fn(),
  fetchAgents: vi.fn(),
  fetchLogins: vi.fn(),
}))
vi.mock("@/lib/client/api", () => api)

import { agentsResource, resetResources } from "@/lib/client"
import type { StoreTab } from "../defineStoreTab"
import { AGENTS_TAB, CONNECTORS_TAB, SKILLS_TAB } from "../libraryTabs"
import { StoreWindow } from "../StoreWindow"

/** What the fake library holds; each test names its own items, as actions under way outlive a view. */
let library: StoreItemDetail[] = []

function item(name: string, more: Partial<StoreItemDetail> = {}): StoreItemDetail {
  const isInstalled = more.state !== undefined && more.state !== "available"
  return {
    kind: "agent", catalogue: "wshobson-agents", entry: name, name, description: `${name} does things`, source: "wshobson/agents", group: null,
    url: `https://example.com/${name}`, state: "available", installedId: isInstalled ? `id-${name}` : null,
    contains: { skills: [], connectors: [] }, unapplied: [], connection: null, logins: [], ...more,
  }
}

const isSame = (first: StoreItemIdentity, second: StoreItemIdentity) =>
  first.kind === second.kind && first.catalogue === second.catalogue && first.entry === second.entry

function change(target: StoreItemIdentity, more: Partial<StoreItem>): StoreItemDetail {
  library = library.map((held) => isSame(held, target) ? { ...held, ...more } : held)
  return library.find((held) => isSame(held, target))!
}

beforeEach(() => {
  library = []
  api.fetchStoreItems.mockImplementation(async () => ({ items: library, nextCursor: null, notice: null }))
  api.fetchStoreItem.mockImplementation(async (target: StoreItemIdentity) => library.find((held) => isSame(held, target)))
  api.installStoreItem.mockImplementation(async (target: StoreItemIdentity) => change(target, { state: "installed", installedId: `id-${target.entry}` }))
  api.removeStoreItem.mockImplementation(async (installedId: string) => {
    change(library.find((held) => held.installedId === installedId)!, { state: "available", installedId: null })
  })
  api.fetchAgents.mockResolvedValue([])
  api.fetchLogins.mockResolvedValue([])
})

afterEach(() => {
  resetResources()
  vi.resetAllMocks()
})

async function open(tab: StoreTab, ...items: StoreItemDetail[]) {
  library = items
  render(<StoreWindow tabs={[tab]} onClose={() => {}} />)
  await screen.findByRole("article")
  await waitFor(() => expect(screen.queryByText("Loading details…")).toBeNull())
}

const button = (name: string) => screen.queryByRole("button", { name })
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const offered = () => ["Install", "Update", "Remove"].filter((name) => button(name))

describe("search", () => {
  it("asks for the chosen filter as the source, and for none under the first one", async () => {
    await open(SKILLS_TAB, item("pdf", { kind: "skill" }))
    expect(api.fetchStoreItems.mock.lastCall?.[0]).toMatchObject({ kind: "skill", source: undefined })

    press("Filter")
    fireEvent.click(screen.getByRole("option", { name: "Installed" }))

    await waitFor(() => expect(api.fetchStoreItems.mock.lastCall?.[0]).toMatchObject({ kind: "skill", source: "installed" }))
  })

  it("shows the notice above the items that could be read", async () => {
    api.fetchStoreItems.mockResolvedValue({ items: [item("with-notice")], nextCursor: null, notice: "anthropics/skills could not be read." })

    await open(AGENTS_TAB, item("with-notice"))

    expect(screen.getByText("anthropics/skills could not be read.")).toBeInTheDocument()
    expect(screen.getByRole("option", { name: /with-notice/ })).toBeInTheDocument()
  })
})

describe("actions", () => {
  it.each([
    ["available", ["Install"]],
    ["installed", ["Remove"]],
    ["update_available", ["Update", "Remove"]],
  ] as const)("offers for an entry that is %s: %j", async (state, actions) => {
    await open(AGENTS_TAB, item(`agent-${state}`, { state }))

    expect(offered()).toEqual(actions)
  })

  it("offers none for an agent of the owner's own", async () => {
    await open(AGENTS_TAB, item("mine", { catalogue: "own", source: "Your own", state: "installed", installedId: null }))

    expect(offered()).toEqual([])
    expect(screen.getByText("~/.os/chezmoi/dot_agents/agents/")).toBeInTheDocument()
  })

  it("shows why a detail cannot be read and offers no install", async () => {
    api.fetchStoreItem.mockRejectedValue(new Error("Its server needs a container."))

    await open(AGENTS_TAB, item("unusable"))

    expect(await screen.findByText("Its server needs a container.")).toBeInTheDocument()
    expect(offered()).toEqual([])
  })

  it("installs, repeats the search and renews the composer's agents", async () => {
    const stopWatching = agentsResource.subscribe(() => {})
    await agentsResource.load()
    await open(AGENTS_TAB, item("reviewer"))
    const searchCount = api.fetchStoreItems.mock.calls.length

    press("Install")

    await waitFor(() => expect(offered()).toEqual(["Remove"]))
    expect(await screen.findByRole("option", { name: /reviewer Installed/ })).toBeInTheDocument()
    expect(api.fetchStoreItems).toHaveBeenCalledTimes(searchCount + 1)
    expect(api.fetchAgents).toHaveBeenCalledTimes(2)
    stopWatching()
  })

  it("shows a running install and starts no second one, also after another entry was opened", async () => {
    const install = Promise.withResolvers<StoreItemDetail>()
    api.installStoreItem.mockReturnValue(install.promise)
    await open(AGENTS_TAB, item("slow"), item("other"))
    press("Install")

    fireEvent.click(screen.getByRole("option", { name: /other/ }))
    fireEvent.click(screen.getByRole("option", { name: /slow/ }))

    expect(screen.getByText("Installing…")).toBeInTheDocument()
    expect(button("Install")).toBeDisabled()
    await act(async () => install.resolve(change(library[0], { state: "installed", installedId: "id-slow" })))
    await waitFor(() => expect(offered()).toEqual(["Remove"]))
    expect(api.installStoreItem).toHaveBeenCalledTimes(1)
  })

  it("shows why an install failed and offers it again", async () => {
    api.installStoreItem.mockRejectedValue(new Error("The source does not answer."))
    await open(AGENTS_TAB, item("unreachable"))

    press("Install")

    expect(await screen.findByText("The source does not answer.")).toBeInTheDocument()
    expect(button("Install")).toBeEnabled()
  })

  it("removes only after asking", async () => {
    await open(AGENTS_TAB, item("retired", { state: "installed" }))

    press("Remove")

    expect(screen.getByRole("group", { name: /Remove retired\? Threads already running with it keep it/ })).toBeInTheDocument()
    expect(api.removeStoreItem).not.toHaveBeenCalled()

    press("Yes")

    await waitFor(() => expect(offered()).toEqual(["Install"]))
    expect(api.removeStoreItem).toHaveBeenCalledWith("id-retired")
  })
})

describe("connectors", () => {
  it("offers the sign-in of an installed connector and the line that names it", async () => {
    api.fetchLogins.mockResolvedValue([
      { id: "connector:notion", label: "Notion", state: "signed_out", methods: [{ method: "browser", label: "Browser" }], canSignOut: false, note: null },
    ])

    await open(CONNECTORS_TAB, item("notion", { kind: "connector", state: "installed", connection: "https://mcp.notion.com/mcp", logins: ["connector:notion"] }))

    expect(await screen.findByRole("button", { name: "Sign in" })).toBeInTheDocument()
    expect(screen.getByText("https://mcp.notion.com/mcp")).toBeInTheDocument()
    expect(screen.getByText("connectors: [notion]")).toBeInTheDocument()
  })

  it("adds one by address: warns about a query string, shows a refusal, then lists it", async () => {
    await open(CONNECTORS_TAB, item("linear", { kind: "connector" }))
    press("Add by address")
    const form = within(screen.getByRole("dialog", { name: "Add a connector by its address" }))
    const typeAddress = (value: string) => fireEvent.change(form.getByLabelText("Address"), { target: { value } })

    typeAddress("https://example.com/mcp")
    expect(form.queryByText(/stored in plain text/)).toBeNull()
    typeAddress("https://example.com/mcp?key=1")
    expect(form.getByText(/stored in plain text/)).toBeInTheDocument()

    api.installConnectorAt.mockRejectedValueOnce(new Error("No MCP server answers there."))
    fireEvent.click(form.getByRole("button", { name: "Add" }))
    expect(await form.findByText("No MCP server answers there.")).toBeInTheDocument()

    const added = item("context7", { kind: "connector", catalogue: "address", entry: "https://mcp.context7.com/mcp", state: "installed" })
    api.installConnectorAt.mockImplementationOnce(async () => {
      library = [...library, added]
      return added
    })
    typeAddress(added.entry)
    fireEvent.click(form.getByRole("button", { name: "Add" }))

    expect(await screen.findByRole("option", { name: /context7 Installed/ })).toBeInTheDocument()
    expect(api.installConnectorAt).toHaveBeenLastCalledWith(added.entry, undefined)
  })
})

// The store's Pi packages tab against a fake npm registry: search, installed marks, resources, commands and repository links.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const api = vi.hoisted(() => ({ fetchPiPackages: vi.fn() }))
vi.mock("@/lib/client/api", () => api)

import { StoreWindow } from "../StoreWindow"
import { STORE_TABS } from "../storeTabs"
import { webUrl } from "../piPackages"

function hit(name: string, monthly: number, date: string) {
  const links = { repository: `git+https://github.com/me/${name}.git` }
  return { downloads: { monthly }, package: { name, version: "1.0.0", description: `${name} does things`, date, publisher: { username: "me" }, links } }
}

const CATALOGUE = [hit("pi-small", 10, "2026-01-01"), hit("pi-lens", 5000, "2025-01-01"), hit("pi-next", 20, "2024-01-01")]
const FIRST_PAGE_LENGTH = 2
const searches: { text: string | null; from: string | null }[] = []

beforeEach(() => {
  searches.length = 0
  api.fetchPiPackages.mockResolvedValue([{ source: "npm:pi-lens", npm: "pi-lens" }, { source: "./local", npm: null }])
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (!url.includes("/-/v1/search")) return Response.json({ pi: { extensions: ["./index.ts"], skills: ["./skills"] } })
    const { searchParams } = new URL(url)
    searches.push({ text: searchParams.get("text"), from: searchParams.get("from") })
    const from = Number(searchParams.get("from"))
    return Response.json({ total: CATALOGUE.length, objects: CATALOGUE.slice(from, from + FIRST_PAGE_LENGTH) })
  }))
})

afterEach(() => vi.unstubAllGlobals())

async function openPiPackages() {
  render(<StoreWindow tabs={STORE_TABS} onClose={() => {}} />)
  await screen.findByRole("option", { name: /pi-small/ })
}

describe("Pi packages tab", () => {
  it("searches the keyword plus the typed text and shows the total only without one", async () => {
    await openPiPackages()
    expect(searches).toEqual([{ text: "keywords:pi-package", from: "0" }])
    expect(screen.getByText("3")).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText("Search Pi packages"), { target: { value: "mcp" } })

    await waitFor(() => expect(searches.at(-1)).toEqual({ text: "keywords:pi-package mcp", from: "0" }))
    await screen.findByRole("option", { name: /pi-small/ })
    expect(screen.queryByText("3")).toBeNull()
  })

  it("loads the next page from where the last one ended, until all are there", async () => {
    await openPiPackages()

    fireEvent.click(screen.getByText("Load more"))

    expect(await screen.findByRole("option", { name: /pi-next/ })).toBeInTheDocument()
    expect(searches.at(-1)?.from).toBe("2")
    expect(screen.queryByText("Load more")).toBeNull()
  })

  it.each([
    ["Relevance", "pi-small"],
    ["Downloads", "pi-lens"],
    ["Recently updated", "pi-small"],
  ])("sorts by %s", async (sort, first) => {
    await openPiPackages()

    fireEvent.click(screen.getByRole("button", { name: "Sort" }))
    fireEvent.click(screen.getByRole("option", { name: sort }))

    expect(screen.getAllByRole("option")[0]).toHaveTextContent(first)
  })

  it("marks installed packages", async () => {
    await openPiPackages()

    expect(screen.getAllByLabelText("Installed")).toHaveLength(1)
    expect(screen.getByRole("option", { name: /pi-lens Installed/ })).toBeInTheDocument()
  })

  it("lists packages without marks when the installed ones cannot be read", async () => {
    api.fetchPiPackages.mockRejectedValue(new Error("No host access"))

    await openPiPackages()

    expect(screen.queryByLabelText("Installed")).toBeNull()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("lists packages without marks when reading the installed ones hangs", async () => {
    api.fetchPiPackages.mockImplementation((signal: AbortSignal) => new Promise((_, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason))
    }))

    render(<StoreWindow tabs={STORE_TABS} onClose={() => {}} />)

    expect(await screen.findByRole("option", { name: /pi-small/ }, { timeout: 4000 })).toBeInTheDocument()
    expect(screen.queryByLabelText("Installed")).toBeNull()
  })

  it("shows the first package's resources, commands and links", async () => {
    await openPiPackages()

    expect(await screen.findByText("extensions")).toBeInTheDocument()
    expect(screen.getByText("skills")).toBeInTheDocument()
    expect(screen.queryByText("themes")).toBeNull()
    expect(screen.getByText("pi -e npm:pi-small")).toBeInTheDocument()
    expect(screen.getByText("pi install npm:pi-small")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "GitHub" })).toHaveAttribute("href", "https://github.com/me/pi-small")
    expect(screen.getByRole("link", { name: "npm" })).toHaveAttribute("href", "https://www.npmjs.com/package/pi-small")
  })

  it("offers no install command for an installed package", async () => {
    await openPiPackages()

    fireEvent.click(screen.getByRole("option", { name: /pi-lens/ }))

    expect(screen.getByText("pi -e npm:pi-lens")).toBeInTheDocument()
    expect(screen.queryByText("pi install npm:pi-lens")).toBeNull()
  })
})

describe("webUrl", () => {
  it.each([
    ["git+https://github.com/me/x.git", "https://github.com/me/x"],
    ["git://github.com/me/x.git", "https://github.com/me/x"],
    ["git+ssh://git@github.com/me/x.git", "https://github.com/me/x"],
    ["git@gitlab.com:me/x.git", "https://gitlab.com/me/x"],
    ["https://codeberg.org/me/x", "https://codeberg.org/me/x"],
  ])("turns %s into the page a browser opens", (repository, page) => {
    expect(webUrl(repository)).toBe(page)
  })
})

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"

vi.mock("@/lib/backend/api", () => ({
  fetchPiPackages: vi.fn(async () => [{ source: "npm:pi-lens", npm: "pi-lens" }, { source: "./local", npm: null }]),
}))

import { PiPackageGallery, webUrl } from "../PiPackageGallery"

function hit(name: string, monthly: number, date: string) {
  const links = { repository: `git+https://github.com/me/${name}.git` }
  return { downloads: { monthly }, package: { name, version: "1.0.0", description: `${name} does things`, date, publisher: { username: "me" }, links } }
}

const searches: string[] = []

beforeEach(() => {
  searches.length = 0
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (url.includes("/-/v1/search")) {
      searches.push(new URL(url).searchParams.get("text") ?? "")
      return Response.json({ total: 2, objects: [hit("pi-small", 10, "2026-01-01"), hit("pi-lens", 5000, "2025-01-01")] })
    }
    return Response.json({ pi: { extensions: ["./index.ts"], skills: ["./skills"] } })
  }))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("PiPackageGallery", () => {
  it("lists pi-package hits, marks installed ones and shows the first one's resources and commands", async () => {
    render(<PiPackageGallery onClose={() => {}} />)

    await screen.findByText("pi-small", { selector: "span" })
    expect(searches[0]).toBe("keywords:pi-package")
    expect(screen.getAllByLabelText("Installed")).toHaveLength(1)
    expect(await screen.findByText("extensions")).toBeTruthy()
    expect(screen.getByText("skills")).toBeTruthy()
    expect(screen.getByText("pi -e npm:pi-small")).toBeTruthy()
    expect(screen.getByText("pi install npm:pi-small")).toBeTruthy()
  })

  it("links the GitHub repository", async () => {
    render(<PiPackageGallery onClose={() => {}} />)

    expect((await screen.findByText("GitHub")).closest("a")?.getAttribute("href")).toBe("https://github.com/me/pi-small")
  })

  it("offers no install command for an installed package", async () => {
    render(<PiPackageGallery onClose={() => {}} />)

    fireEvent.click(await screen.findByText("pi-lens", { selector: "span" }))

    await waitFor(() => expect(screen.getByText("pi -e npm:pi-lens")).toBeTruthy())
    expect(screen.queryByText("pi install npm:pi-lens")).toBeNull()
  })

  it("adds the typed text to the search", async () => {
    render(<PiPackageGallery onClose={() => {}} />)
    await screen.findByText("pi-small", { selector: "span" })

    fireEvent.change(screen.getByLabelText("Search packages"), { target: { value: "mcp" } })

    await waitFor(() => expect(searches).toContain("keywords:pi-package mcp"))
  })
})

describe("webUrl", () => {
  it("turns npm's repository forms into the page a browser opens", () => {
    expect(webUrl("git+https://github.com/me/x.git")).toBe("https://github.com/me/x")
    expect(webUrl("git://github.com/me/x.git")).toBe("https://github.com/me/x")
    expect(webUrl("git+ssh://git@github.com/me/x.git")).toBe("https://github.com/me/x")
    expect(webUrl("git@gitlab.com:me/x.git")).toBe("https://gitlab.com/me/x")
    expect(webUrl("https://codeberg.org/me/x")).toBe("https://codeberg.org/me/x")
  })
})

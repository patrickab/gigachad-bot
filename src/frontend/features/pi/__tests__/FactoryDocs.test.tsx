// Tests of the Factory sidebar's Docs tab: the map's directory tree with token subtotals (mapAgentView) and the tab over the
// captured `map.agentView` answer (FactoryDocs): totals, kind marks, a part's text, the role switch and an unknown shape.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { MapViewPart } from "agent-factory/answers"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
vi.mock("@/lib/client/api", () => api)

import { CAPTURED_MAP_AGENT_VIEW } from "../../../lib/domain/__tests__/mapAgentViewCaptured"
import { FactoryDocs } from "../FactoryDocs"
import { mapDirectoryTree, type MapDirectoryNode } from "../mapAgentView"

const part = (path: string, tokens: number, kind: MapViewPart["kind"] = "on-demand"): MapViewPart =>
  ({ name: path === "" ? "(repository root)" : `${path}/`, path, kind, chars: tokens * 4, tokens, text: "" })

/** Each node as `path=tokens`, depth first. */
const subtotals = (node: MapDirectoryNode): string[] => [`${node.path}=${node.tokens}`, ...node.children.flatMap(subtotals)]

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
})

describe("mapDirectoryTree", () => {
  it("nests the parts by directory and sums each folder's parts at or below it", () => {
    const parts = [part("", 100, "always"), part("", 10), part("src", 5), part("src/lib", 7), part("src/lib/deep", 3), part("docs", 2)]
    expect(subtotals(mapDirectoryTree(parts))).toEqual(["=127", "src=15", "src/lib=10", "src/lib/deep=3", "docs=2"])
  })

  it("gives a directory the answer skips its node, so no part is dropped", () => {
    expect(subtotals(mapDirectoryTree([part("a/b", 4)]))).toEqual(["=4", "a=4", "a/b=4"])
  })
})

describe("FactoryDocs", () => {
  const view = CAPTURED_MAP_AGENT_VIEW

  it("shows the totals, the tree with subtotals and kinds, and a part's text on click", async () => {
    api.callFactory.mockResolvedValue(view)
    render(<FactoryDocs repo={view.repo} />)

    expect(await screen.findByText("298k tokens · 17.9k always loaded")).toBeInTheDocument()
    expect(api.callFactory).toHaveBeenCalledWith("map.agentView", { repo: view.repo, role: "orchestrator" })
    const moduleMap = screen.getByRole("button", { name: /^module map/ })
    expect(moduleMap).toHaveTextContent("module mapalways loaded17.9k")
    expect(screen.getByRole("button", { name: /^\(repository root\)/ })).toHaveTextContent("on demand347")
    expect(screen.getByRole("button", { name: /^genai-host\// })).toHaveTextContent("genai-host/1.46k")

    fireEvent.click(moduleMap)
    expect(screen.getByText(/\.gitmodules/)).toBeInTheDocument()
  })

  it("opens a folder to its own view and subdirectories, each with its kind and tokens in the meta columns", async () => {
    api.callFactory.mockResolvedValue(view)
    render(<FactoryDocs repo={view.repo} />)
    const metaOf = (row: HTMLElement) =>
      [...row.querySelectorAll("[data-cell='meta'] [data-column]")].map((cell) => [cell.getAttribute("data-column"), cell.textContent])

    const genaiHost = await screen.findByRole("button", { name: /^genai-host\// })
    expect(genaiHost).toHaveAttribute("aria-expanded", "false")
    expect(metaOf(genaiHost)).toEqual([["kind", ""], ["tokens", "1.46k"]])
    expect(screen.queryByRole("button", { name: /^this directory/ })).toBeNull()

    fireEvent.click(genaiHost)
    expect(metaOf(screen.getByRole("button", { name: /^this directory/ }))).toEqual([["kind", "on demand"], ["tokens", "44"]])
    const source = screen.getByRole("button", { name: /^src\// })
    expect(metaOf(source)).toEqual([["kind", ""], ["tokens", "1.41k"]])

    fireEvent.click(source)
    const host = screen.getByRole("button", { name: /^host\// })
    expect(metaOf(host)).toEqual([["kind", "on demand"], ["tokens", "1.17k"]])
    fireEvent.click(host)
    expect(host).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByText(/genai-host\/src\/host\/ — \?/)).toBeInTheDocument()
  })

  it("reads the coder's view on the role switch", async () => {
    api.callFactory.mockResolvedValue(view)
    render(<FactoryDocs repo={view.repo} />)
    await screen.findByText("298k tokens · 17.9k always loaded")

    api.callFactory.mockResolvedValue({ ...view, role: "coder", parts: [], alwaysTokens: 1000, onDemandTokens: 0, totalTokens: 1000 })
    fireEvent.click(screen.getByRole("button", { name: "Coder" }))
    expect(await screen.findByText("1k tokens · 1k always loaded")).toBeInTheDocument()
    expect(api.callFactory).toHaveBeenLastCalledWith("map.agentView", { repo: view.repo, role: "coder" })
  })

  it("loads the explorer on the repository only once it is chosen, and goes back to the agent's view", async () => {
    api.callFactory.mockResolvedValue(view)
    render(<FactoryDocs repo="/home/me/git/my repo" />)
    await screen.findByText("298k tokens · 17.9k always loaded")
    expect(screen.queryByTitle("Repo map explorer")).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Explorer" }))
    const page = expect.stringMatching(/\/repo-map\/explorer\/#\/my%20repo$/)
    expect(screen.getByTitle("Repo map explorer")).toHaveAttribute("src", page)
    expect(screen.getByRole("link", { name: "Open in a new tab" })).toHaveAttribute("href", page)

    fireEvent.click(screen.getByRole("button", { name: "Orchestrator" }))
    expect(screen.queryByTitle("Repo map explorer")).toBeNull()
    expect(screen.getByText("298k tokens · 17.9k always loaded")).toBeInTheDocument()
  })

  it("names the problem of an answer it does not understand", async () => {
    api.callFactory.mockResolvedValue({ ...view, parts: "none" })
    render(<FactoryDocs repo={view.repo} />)

    expect(await screen.findByText(/The map could not be read/)).toHaveTextContent("map.agentView: parts is string")
  })
})

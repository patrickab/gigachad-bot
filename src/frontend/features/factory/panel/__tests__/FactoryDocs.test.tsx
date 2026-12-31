// Tests of the view of what agents read of the repository map: its directory tree, token sums and shown text.
import { afterEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { MapViewPart } from "agent-factory/answers"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
vi.mock("@/lib/client/api", () => api)

import { CAPTURED_MAP_AGENT_VIEW } from "@/lib/domain/__tests__/mapAgentViewCaptured"
import { FactoryDocPart, FactoryDocs } from "../FactoryDocs"
import { mapDirectoryTree, type MapDirectoryNode } from "../mapAgentView"

const part = (path: string, tokens: number, kind: MapViewPart["kind"] = "on-demand"): MapViewPart =>
  ({ name: path === "" ? "(repository root)" : `${path}/`, path, kind, chars: tokens * 4, tokens, text: "" })

/** Each node as `path=tokens`, depth first. */
const subtotals = (node: MapDirectoryNode): string[] => [`${node.path}=${node.tokens}`, ...node.children.flatMap(subtotals)]

afterEach(() => { api.callFactory.mockReset() })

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
  const onOpenPart = vi.fn()
  const renderDocs = () => render(<FactoryDocs repo={view.repo} shownPart={null} onOpenPart={onOpenPart} />)

  it("shows the totals, the tree with subtotals and kinds, and opens a part on click", async () => {
    api.callFactory.mockResolvedValue(view)
    renderDocs()

    expect(await screen.findByText("298k tokens · 17.9k always loaded")).toBeInTheDocument()
    expect(api.callFactory).toHaveBeenCalledWith("map.agentView", { repo: view.repo, role: "orchestrator" })
    const moduleMap = screen.getByRole("button", { name: /^module map/ })
    expect(moduleMap).toHaveTextContent("module mapalways loaded17.9k")
    expect(screen.getByRole("button", { name: /^\(repository root\)/ })).toHaveTextContent("on demand347")
    expect(screen.getByRole("button", { name: /^genai-host\// })).toHaveTextContent("genai-host/1.46k")

    fireEvent.click(moduleMap)
    expect(onOpenPart).toHaveBeenCalledWith("orchestrator", "module map")
  })

  it("opens a folder to its own view and subdirectories, each with its kind and tokens in the meta columns", async () => {
    api.callFactory.mockResolvedValue(view)
    renderDocs()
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
    expect(onOpenPart).toHaveBeenLastCalledWith("orchestrator", expect.stringContaining("genai-host/src/host"))
  })

  it("shows the text of a part", async () => {
    api.callFactory.mockResolvedValue(view)
    render(<FactoryDocPart repo={view.repo} role="orchestrator" name="module map" />)
    // Highlighting replaces the text's elements
    await waitFor(() => expect(screen.getByRole("article", { name: "module map" })).toHaveTextContent(".gitmodules"))
  })

  it("reads the map once for the list and every part shown beside it", async () => {
    api.callFactory.mockResolvedValue(view)
    const page = (name: string) => <><FactoryDocs repo="/git/shared" shownPart={name} onOpenPart={onOpenPart} /><FactoryDocPart key={name} repo="/git/shared" role="orchestrator" name={name} /></>
    const { rerender } = render(page("module map"))
    await screen.findByText(/\.gitmodules/)
    rerender(page("(repository root)"))

    expect(await screen.findByRole("article", { name: "(repository root)" })).not.toHaveTextContent("Loading…")
    expect(api.callFactory).toHaveBeenCalledTimes(1)
  })

  it("reads the coder's view on the role switch", async () => {
    api.callFactory.mockResolvedValue(view)
    renderDocs()
    await screen.findByText("298k tokens · 17.9k always loaded")

    api.callFactory.mockResolvedValue({ ...view, role: "coder", parts: [], alwaysTokens: 1000, onDemandTokens: 0, totalTokens: 1000 })
    fireEvent.click(screen.getByRole("button", { name: "Coder" }))
    expect(await screen.findByText("1k tokens · 1k always loaded")).toBeInTheDocument()
    expect(api.callFactory).toHaveBeenLastCalledWith("map.agentView", { repo: view.repo, role: "coder" })
  })

  it("names the problem of an answer it does not understand", async () => {
    api.callFactory.mockResolvedValue({ ...view, parts: "none" })
    renderDocs()

    expect(await screen.findByText(/The map could not be read/)).toHaveTextContent("map.agentView: parts is string")
  })
})

import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { FactoryAgentContext } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), fileRootTree: vi.fn(), loadFileViewerText: vi.fn() }))
vi.mock("@/lib/backend/api", () => api)

import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { ContextPanel } from "../ContextPanel"

const part = (name: string, tokens: number, stable: boolean, text: string) => ({ name, source: `/src/${name}`, stable, chars: tokens * 4, tokens, text })
const OLDER: FactoryAgentContext = { role: "coder", at: "2026-01-01T00:00:00Z", cacheShare: null, parts: [part("old-prompt", 50, true, "old text")] }
const NEWER: FactoryAgentContext = {
  role: "coder", at: "2026-01-02T00:00:00Z", cacheShare: 0.6,
  parts: [part("system-prompt", 1200, true, "system text"), part("request", 300, false, "request text")],
}

function renderPanel(handle: string) {
  render(
    <FilePanelProvider>
      <FilePanelSlot />
      <ContextPanel target={{ kind: "agent", handle }} request={1} onClose={() => {}} />
    </FilePanelProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe("ContextPanel", () => {
  it("shows the newest launch, picks an older one and expands a part", async () => {
    api.callFactory.mockResolvedValue({ agent: "coder:t1", contexts: [OLDER, NEWER] })
    renderPanel("coder:t1")
    expect(await screen.findByText("system-prompt")).toBeTruthy()
    expect(screen.getByText("1.2k")).toBeTruthy()
    expect(screen.getByText(/60% cached/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /request/ }))
    expect(await screen.findByText("request text")).toBeTruthy()
    fireEvent.click(screen.getByText(new Date(OLDER.at).toLocaleString(), { exact: false }))
    expect(await screen.findByText("old-prompt")).toBeTruthy()
    expect(screen.queryByText("system-prompt")).toBeNull()
  })

  it("says so when no context was recorded", async () => {
    api.callFactory.mockResolvedValue({ agent: "coder:t2", contexts: [] })
    renderPanel("coder:t2")
    expect(await screen.findByText("No context recorded")).toBeTruthy()
  })

  it("shows a failure's message", async () => {
    api.callFactory.mockRejectedValue(new Error("unknown agent"))
    renderPanel("coder:t3")
    expect((await screen.findByRole("alert")).textContent).toBe("unknown agent")
  })
})

import { act, render, renderHook, waitFor } from "@testing-library/react"
import { useLayoutEffect, useState, type ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useEnabledTools, useSeedEnabledTools } from "@/features/chat/useEnabledTools"
import { chatTools } from "@/features/chat/tools"
import { chatToolsResource, fetchChatTools, resetResources } from "@/lib/client"

const TOOLS = chatTools(undefined)
const KNOWN_TOOLS = TOOLS.map((tool) => tool.name)
let offered: string[] = []

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
  updateUserSettings: vi.fn(async () => ({})),
  fetchChatTools: vi.fn(async () => offered),
}))

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
  offered = KNOWN_TOOLS
  resetResources()
  chatToolsResource.set(KNOWN_TOOLS)
  // Settings cached in the browser count as loaded, so tabs take their tools
  stored.set("user-settings", "{}")
})

afterEach(() => {
  vi.unstubAllGlobals()
})

/** A tab holding its chat's config, as the tab manager does. */
function TestTab({ children, tools = null }: { children: ReactNode; tools?: string[] | null }) {
  const [config, setConfig] = useState<TabConfig>({ ...DEFAULT_TAB_CONFIG, tools: tools as TabConfig["tools"] })
  const [updateConfig] = useState(() => (update: Partial<TabConfig>) => setConfig((current) => ({ ...current, ...update })))
  return <TabContext.Provider value={{ tab: { config }, updateConfig } as TabContextValue}>{children}</TabContext.Provider>
}

function renderTools(tools?: string[]) {
  return renderHook(() => {
    useSeedEnabledTools()
    return useEnabledTools()
  }, { wrapper: ({ children }) => <TestTab tools={tools}>{children}</TestTab> })
}

describe("useEnabledTools", () => {
  it("offers the default tools and toggles one without disturbing the others", () => {
    const { result } = renderTools()

    expect(result.current.enabledTools).toEqual(TOOLS.filter((tool) => tool.defaultEnabled).map((tool) => tool.name))

    act(() => result.current.toggleTool("show_plot"))

    expect(result.current.enabledTools).toEqual(["web_search", "web_fetch"])

    act(() => result.current.toggleTool("show_plot"))

    expect(result.current.enabledTools).toContain("show_plot")
  })

  it.each([
    { enabled: ["web_search", "sandbox_plot"], starts: ["web_search", "web_fetch", "show_plot"] },
    { enabled: ["web_search"], starts: ["web_search", "web_fetch"] },
    { enabled: ["sandbox_plot", "mindmap"], starts: ["show_plot"] },
  ])("takes over the choice $enabled saved before plots and searches were the agents' tools", ({ enabled, starts }) => {
    const known = ["deep_research", "web_search", "sandbox_plot", "diagram", "mindmap", "latex_ocr", "workspace_agent"]
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled, known } }))

    expect(renderTools().result.current.enabledTools).toEqual(starts)
  })

  it("starts a tab an older build left open with the user's choice, and leaves any other tab's tools", () => {
    const old = renderTools(["deep_research", "web_search", "sandbox_plot", "diagram"])
    expect(old.result.current.enabledTools).toEqual(["web_search", "web_fetch", "show_plot"])
    act(() => old.result.current.toggleTool("web_search"))
    expect(old.result.current.enabledTools).toEqual(["web_fetch", "show_plot"])

    expect(renderTools(["web_search"]).result.current.enabledTools).toEqual(["web_search"])
    expect(renderTools([]).result.current.enabledTools).toEqual([])
  })

  it("enables a new default tool in a list saved before it existed, once", () => {
    const known = TOOLS.map((tool) => tool.name).filter((name) => name !== "show_plot")
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: ["web_search"], known } }))

    const before = renderTools()
    expect(before.result.current.enabledTools).toEqual(["web_search", "show_plot"])
    act(() => before.result.current.toggleTool("show_plot"))
    expect(before.result.current.enabledTools).toEqual(["web_search"])
    before.unmount()

    const after = renderTools()
    expect(after.result.current.enabledTools).toEqual(["web_search"])
  })

  it("offers what the server lists: a tool this build does not know, and none the server left out", () => {
    chatToolsResource.set(["new_tool", "web_search"])
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: ["web_search", "show_plot"], known: KNOWN_TOOLS } }))

    const { result } = renderTools()

    expect(result.current.tools.map(({ name, selectorLabel }) => [name, selectorLabel])).toEqual([["web_search", "Web Search"], ["new_tool", "New tool"]])
    expect(result.current.enabledTools).toEqual(["web_search", "new_tool"])
    act(() => result.current.toggleTool("new_tool"))
    expect(result.current.enabledTools).toEqual(["web_search"])
  })

  it("keeps a tab's own tools while the server's list is loading", async () => {
    resetResources()
    offered = [...KNOWN_TOOLS, "new_tool"]

    const { result } = renderTools(["new_tool"])

    await waitFor(() => expect(result.current.tools).toHaveLength(4))
    expect(result.current.enabledTools).toEqual(["new_tool"])
  })

  it("forgets no choice about other tools when the server's list cannot be read", async () => {
    resetResources()
    vi.mocked(fetchChatTools).mockRejectedValueOnce(new Error("down"))
    const saved = { enabled: ["web_search", "tool_on"], known: [...KNOWN_TOOLS, "tool_on", "tool_off"] }
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: saved }))

    const { result } = renderTools(["tool_on"])
    await act(async () => { await vi.mocked(fetchChatTools).mock.results.at(-1)?.value.catch(() => {}) })
    expect(result.current.tools).toHaveLength(KNOWN_TOOLS.length)
    act(() => result.current.toggleTool("web_search"))

    const { enabled_tools } = JSON.parse(localStorage.getItem("user-settings")!)
    expect(enabled_tools.enabled).toContain("tool_on")
    expect(enabled_tools.enabled).not.toContain("tool_off")
    expect(enabled_tools.known).toEqual(expect.arrayContaining(["tool_on", "tool_off"]))
  })

  it("leaves a tool the tab never started with to new chats when another one is toggled", () => {
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: KNOWN_TOOLS, known: KNOWN_TOOLS } }))
    chatToolsResource.set([...KNOWN_TOOLS, "memory_read"])

    const openTab = renderTools(KNOWN_TOOLS)
    act(() => openTab.result.current.toggleTool("show_plot"))

    expect(openTab.result.current.enabledTools).toEqual(["web_search", "web_fetch"])
    expect(renderTools().result.current.enabledTools).toEqual(["web_search", "web_fetch", "memory_read"])
  })

  it("loads a saved list naming the retired memory tool without it", () => {
    const known = [...TOOLS.map((tool) => tool.name), "memory"]
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: ["web_search", "memory"], known } }))

    expect(renderTools().result.current.enabledTools).toEqual(["web_search"])
  })

  it("starts a new tab with the last choice and keeps a toggle in its tab", () => {
    const seen: Record<string, ReturnType<typeof useEnabledTools>> = {}
    function Chat({ name }: { name: string }) {
      useSeedEnabledTools()
      const tools = useEnabledTools()
      useLayoutEffect(() => { seen[name] = tools })
      return null
    }
    const tabs = (names: string[]) => <>{names.map((name) => <TestTab key={name}><Chat name={name} /></TestTab>)}</>
    const { rerender } = render(tabs(["a", "b"]))

    act(() => seen.a.toggleTool("web_search"))

    expect(seen.a.searchEnabled).toBe(false)
    expect(seen.b.searchEnabled).toBe(true)

    rerender(tabs(["a", "b", "new"]))
    expect(seen.new.enabledTools).toEqual(seen.a.enabledTools)
  })
})

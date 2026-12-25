import { act, render, renderHook } from "@testing-library/react"
import { useLayoutEffect, useState, type ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useEnabledTools, useSeedEnabledTools } from "@/features/chat/useEnabledTools"
import { TOOLS } from "@/features/chat/tools"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
  updateUserSettings: vi.fn(async () => ({})),
}))

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
  // Settings cached in the browser count as loaded, so tabs take their tools
  stored.set("user-settings", "{}")
})

afterEach(() => {
  vi.unstubAllGlobals()
})

/** A tab holding its chat's config, as the tab manager does. */
function TestTab({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<TabConfig>(DEFAULT_TAB_CONFIG)
  const [updateConfig] = useState(() => (update: Partial<TabConfig>) => setConfig((current) => ({ ...current, ...update })))
  return <TabContext.Provider value={{ tab: { config }, updateConfig } as TabContextValue}>{children}</TabContext.Provider>
}

function renderTools() {
  return renderHook(() => {
    useSeedEnabledTools()
    return useEnabledTools()
  }, { wrapper: TestTab })
}

describe("useEnabledTools", () => {
  it("offers the default tools and toggles one without disturbing the others", () => {
    const { result } = renderTools()

    expect(result.current.enabledTools).toEqual(TOOLS.filter((tool) => tool.defaultEnabled).map((tool) => tool.name))
    expect(result.current.enabledTools).not.toContain("workspace_agent")

    act(() => result.current.toggleTool("sandbox_plot"))

    expect(result.current.enabledTools).not.toContain("sandbox_plot")
    expect(result.current.enabledTools).toContain("web_search")

    act(() => result.current.toggleTool("workspace_agent"))

    expect(result.current.enabledTools).toContain("workspace_agent")
  })

  it("enables a new default tool in a list saved before it existed, once", () => {
    const known = TOOLS.map((tool) => tool.name).filter((name) => name !== "sandbox_plot")
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: ["web_search"], known } }))

    const before = renderTools()
    expect(before.result.current.enabledTools).toEqual(["web_search", "sandbox_plot"])
    act(() => before.result.current.toggleTool("sandbox_plot"))
    expect(before.result.current.enabledTools).toEqual(["web_search"])
    before.unmount()

    const after = renderTools()
    expect(after.result.current.enabledTools).toEqual(["web_search"])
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

    act(() => seen.a.toggleTool("deep_research"))

    expect(seen.a.researchEnabled).toBe(false)
    expect(seen.b.researchEnabled).toBe(true)

    rerender(tabs(["a", "b", "new"]))
    expect(seen.new.enabledTools).toEqual(seen.a.enabledTools)
  })
})

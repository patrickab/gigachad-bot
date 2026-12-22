import { act, render, renderHook } from "@testing-library/react"
import { useLayoutEffect, type ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { EnabledToolsProvider, useEnabledTools } from "@/features/chat/EnabledToolsContext"
import { TOOLS } from "@/features/chat/tools"

const login = vi.hoisted(() => ({ hostAccess: false }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => login.hostAccess }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
  updateUserSettings: vi.fn(async () => ({})),
}))

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
})

afterEach(() => {
  login.hostAccess = false
  vi.unstubAllGlobals()
})

const tab = (id: string, chatId = id) => ({ tab: { id, chatId } }) as TabContextValue

function InTab({ children }: { children: ReactNode }) {
  return <EnabledToolsProvider><TabContext.Provider value={tab("t")}>{children}</TabContext.Provider></EnabledToolsProvider>
}

function renderTools() {
  return renderHook(() => useEnabledTools(), { wrapper: InTab })
}

describe("useEnabledTools", () => {
  it("offers the default tools and toggles one without disturbing the others", () => {
    const { result } = renderTools()

    expect(result.current.enabledTools).toEqual(TOOLS.filter((tool) => tool.defaultEnabled && !tool.hostOnly).map((tool) => tool.name))
    expect(result.current.enabledTools).not.toContain("workspace_agent")

    act(() => result.current.toggleTool("sandbox_plot"))

    expect(result.current.enabledTools).not.toContain("sandbox_plot")
    expect(result.current.enabledTools).toContain("web_search")

    act(() => result.current.toggleTool("workspace_agent"))

    expect(result.current.enabledTools).toContain("workspace_agent")
  })

  it("offers learn sessions to host logins only", () => {
    const guest = renderTools()
    expect(guest.result.current.enabledTools).not.toContain("start_learn_session")
    guest.unmount()

    login.hostAccess = true
    const host = renderTools()
    expect(host.result.current.enabledTools).toContain("start_learn_session")
  })

  it("enables a new default tool in a list saved before it existed, once", () => {
    login.hostAccess = true
    const known = TOOLS.map((tool) => tool.name).filter((name) => name !== "start_learn_session")
    localStorage.setItem("user-settings", JSON.stringify({ enabled_tools: { enabled: ["web_search"], known } }))

    const before = renderTools()
    expect(before.result.current.enabledTools).toEqual(["web_search", "start_learn_session"])
    act(() => before.result.current.toggleTool("start_learn_session"))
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

  it("keeps an opted-out default tool off across reloads", () => {
    const first = renderTools()
    act(() => first.result.current.toggleTool("web_search"))
    first.unmount()

    const second = renderTools()
    expect(second.result.current.enabledTools).not.toContain("web_search")
    expect(second.result.current.enabledTools).toContain("deep_research")
  })

  it("keeps a toggle in its tab's chat: another tab under the same provider keeps its tools and research block", () => {
    const seen: Record<string, ReturnType<typeof useEnabledTools>> = {}
    function Composer({ name }: { name: string }) {
      const tools = useEnabledTools()
      useLayoutEffect(() => { seen[name] = tools })
      return null
    }
    const tabs = (aChat: string) => <EnabledToolsProvider>
      <TabContext.Provider value={tab("a", aChat)}><Composer name="a" /></TabContext.Provider>
      <TabContext.Provider value={tab("b")}><Composer name="b" /></TabContext.Provider>
    </EnabledToolsProvider>
    const { rerender } = render(tabs("a"))
    expect(seen.b.researchEnabled).toBe(true)

    act(() => seen.a.toggleTool("deep_research"))

    expect(seen.a.researchEnabled).toBe(false)
    expect(seen.b.researchEnabled).toBe(true)
    expect(seen.b.enabledTools).toContain("deep_research")

    // Another chat in the tab starts from the last saved choice, as a remounted tab did
    act(() => seen.b.toggleTool("web_search"))
    rerender(tabs("a2"))
    expect(seen.a.enabledTools).not.toContain("web_search")
    expect(seen.a.researchEnabled).toBe(true)
  })
})

/** What the front thread opens shows beside it: its tab comes to the front first, when another one is there. */
import { render } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { frontTab } from "@/components/ui/snap-view/content"
import { ShowTabContext, TabContext, type TabContextValue } from "@/contexts/TabContext"
import { frontThread, PublishFrontThread } from "../frontThread"

const openBeside = vi.hoisted(() => vi.fn())
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => openBeside }))

afterEach(() => frontTab.set(null))

it("brings the thread's tab to the front for a file, unless it is there", () => {
  const showTab = vi.fn()
  const tab = { tab: { id: "chat" }, isActive: true } as TabContextValue
  frontTab.set("chat")
  render(<ShowTabContext.Provider value={showTab}><TabContext.Provider value={tab}><PublishFrontThread threadId="t1" repo="/repo" isFactorySession={false} insert={vi.fn()} /></TabContext.Provider></ShowTabContext.Provider>)
  frontThread.get()?.openFile("/repo/a.py", 3)
  expect(showTab).not.toHaveBeenCalled()
  frontTab.set("finding")
  frontThread.get()?.openFile("/repo/a.py", 3)
  expect(showTab).toHaveBeenCalledExactlyOnceWith("chat")
  expect(openBeside).toHaveBeenCalledTimes(2)
})

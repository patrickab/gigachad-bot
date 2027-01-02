// Another session in a workbench's chat ends the one shown, with the file edited in its Diff tab: that is stored first.
import { act, fireEvent, render, screen } from "@testing-library/react"
import type { ReactNode } from "react"
import { beforeAll, beforeEach, expect, it, vi } from "vitest"
import { installFakeThreadBackend } from "@/__tests__/threadBackend"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { openedChat, workbenchThread } from "./chatFixtures"
import { WorkbenchChat, type WorkbenchChatState } from "../WorkbenchChat"

const cwd = "/work"
const save = vi.hoisted(() => vi.fn<() => Promise<boolean>>())

vi.mock("@/lib/client", async (original) => ({
  ...await original<object>(),
  fetchWorkbenchChats: async () => ({ link: {}, threads: ["shown", "other"].map((id) => workbenchThread(id, { title: id, cwd: "/work" })) }),
}))
// The real thread tab around an editor in the place of its Diff tab's
vi.mock("@/features/pi/ThreadView", () => ({
  ThreadView: function DiffEditor({ threadId }: { threadId: string }) {
    useSavesOnMove(`checkout-diff:${threadId}`, save)
    return <p>thread {threadId}</p>
  },
}))
vi.mock("@/features/pi/useThreadWorkspace", () => ({ useThreadWorkspace: () => ({ controls: null, panel: null }) }))
vi.mock("@/features/pi/ThreadWidgets", () => ({ ThreadWidgets: ({ children }: { children: ReactNode }) => children }))
vi.mock("@/features/editor/FilePanel", () => ({
  usePanelTabShown: () => false, usePanelView: () => ({ isShown: false, open: () => {}, close: () => {}, toggle: () => {} }),
  useOpenFile: () => () => {}, useRevealPanelTab: () => () => {}, PanelLauncher: () => null, PinnedPanel: () => null,
}))

const select = vi.fn()
const reset = vi.fn()
const press = (name: string) => act(async () => { fireEvent.click(screen.getByRole("button", { name })) })

beforeAll(installFakeThreadBackend)
beforeEach(async () => {
  select.mockClear()
  reset.mockClear()
  const chat = { path: "/work/notes.md", opened: openedChat({ id: "shown", cwd }), error: null, lead: undefined, pending: false, onLeadSent: () => {}, isSwitching: false, retry: () => {}, select, reset }
  const state: WorkbenchChatState = { chat, visited: null, insertion: null, quote: () => {}, onInserted: () => {}, outgoing: null, submit: async () => true, threadId: async () => "shown" }
  await act(async () => {
    render(<TopBarSlotProvider>
      <TopBarSlot name="sessions">{(ref) => <div ref={ref} />}</TopBarSlot>
      <WorkbenchChat state={state} modelProps={{} as PiCatalogProps} />
    </TopBarSlotProvider>)
  })
})

it.each([true, false])("leaves its session only once the file edited there is stored: %s", async (isStored) => {
  const stored = Promise.withResolvers<boolean>()
  save.mockReturnValue(stored.promise)
  await press("Sessions of this file")
  await press("other")
  expect(select).not.toHaveBeenCalled()
  await act(async () => stored.resolve(isStored))
  expect(select.mock.calls).toEqual(isStored ? [["other"]] : [])

  await press("New session")
  expect(reset).toHaveBeenCalledTimes(isStored ? 1 : 0)
})

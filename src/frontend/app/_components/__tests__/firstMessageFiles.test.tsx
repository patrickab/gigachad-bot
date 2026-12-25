// The files of an empty chat's first message: with a folder picked it starts an agent session, which takes images only.
// - The real `TabContent`, composer and folder picker; the tab's surface is stubbed to its chat, so an asked-for item is the opened session
// - Attachments go in through the composer handle of `useTabChat`, as the mounted-file and document pickers add them
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode, RefObject } from "react"
import { composerEditor, draftText, sendText } from "@/components/ui/__tests__/composerDriver"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { newPiItem, TabContext, type TabContextValue } from "@/contexts/TabContext"
import type { ChatInputHandle } from "@/features/chat/composer/ChatInput"
import { resetResources } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"

const { composer, chatRequests } = vi.hoisted(() => ({
  composer: { ref: null as RefObject<ChatInputHandle | null> | null },
  chatRequests: [] as unknown[],
}))

vi.mock("../useTabChat", async (importOriginal) => {
  const { useTabChat } = await importOriginal<typeof import("../useTabChat")>()
  return {
    useTabChat: (options: Parameters<typeof useTabChat>[0]) => {
      const tabChat = useTabChat(options)
      composer.ref = tabChat.chatInputRef
      return tabChat
    },
  }
})
vi.mock("../WorkspaceSurface", () => ({ WorkspaceSurface: ({ chatBody }: { chatBody: ReactNode }) => chatBody }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fileRootPaths: async () => ["/mnt/notes"],
  fetchPiRepositories: async () => [],
  fetchThreads: async () => [],
  fetchHarnesses: async () => [],
  fetchSkills: async () => [],
  saveChat: async () => {},
  createChatStream: (request: unknown) => {
    chatRequests.push(request)
    return { abort: () => {}, async *[Symbol.asyncIterator]() { yield { event: "done", data: "" } } }
  },
}))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/hooks/useResource")>(),
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => ({ refreshAll: async () => {} }) }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useHostAccess: () => true,
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
// Not shown here, and most of what this file would import
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.mock("@/features/editor/ShellTerminal", () => ({ openAgentTerminal: () => {} }))

vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
/** A socket that never opens: the lists are read over HTTP only. */
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })
// jsdom has no layout or scrolling
beforeAll(() => { Element.prototype.scrollIntoView = () => {} })

const { TabContent } = await import("../TabContent")

const attachmentOf = (name: string, mime: string): Attachment => ({ name, mime, url: `/uploads/${name}`, active: true })
const PDF = attachmentOf("report.pdf", "application/pdf")
const VIDEO = attachmentOf("demo.mp4", "video/mp4")
const IMAGE = attachmentOf("sketch.png", "image/png")

const noop = () => {}
const emptyTab: TabContextValue = {
  tab: {
    id: "t1", chatId: "c1", historyFile: null, title: null,
    config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, workspaceItem: null, itemHidden: false,
  },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

/** An empty chat; answers the spy asked to open the session. */
async function renderEmptyChat() {
  const onOpenItem = vi.fn()
  await act(async () => {
    render(<TabContext.Provider value={emptyTab}><TabContent onOpenChat={noop} onOpenItem={onOpenItem} reveal={{ historyFile: null, qaIndex: null, seq: 0 }} /></TabContext.Provider>)
  })
  return onOpenItem
}

async function pickFolder() {
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Project: none" })))
  fireEvent.click(await screen.findByRole("option", { name: /Not yet used/ }))
  await act(async () => fireEvent.click(await screen.findByRole("option", { name: "notes" })))
}

async function sendWith(attachments: Attachment[]) {
  act(() => attachments.forEach((attachment) => composer.ref!.current!.addAttachment(attachment)))
  await act(async () => sendText(composerEditor(), "summarise this"))
}

afterEach(() => {
  cleanup()
  resetResources()
  chatRequests.length = 0
})

describe("an empty chat's first message", () => {
  it.each([
    { file: "a PDF", attachments: [PDF], refused: ["report.pdf"] },
    { file: "a video", attachments: [VIDEO], refused: ["demo.mp4"] },
    { file: "an image beside a PDF", attachments: [IMAGE, PDF], refused: ["report.pdf"] },
  ])("with $file opens no session in a picked folder, names the file and keeps the draft", async ({ attachments, refused }) => {
    const onOpenItem = await renderEmptyChat()
    await pickFolder()
    await sendWith(attachments)

    expect(onOpenItem).not.toHaveBeenCalled()
    expect(chatRequests).toEqual([])
    const notice = screen.getByText(/takes images only/)
    for (const name of refused) expect(notice.textContent).toContain(name)
    expect(notice.textContent).not.toContain(IMAGE.name)
    expect(draftText(composerEditor())).toBe("summarise this")
    for (const { name } of attachments) expect(screen.getByText(name)).toBeInTheDocument()
  })

  it("with an image opens the session in the picked folder", async () => {
    const onOpenItem = await renderEmptyChat()
    await pickFolder()
    await sendWith([IMAGE])

    expect(onOpenItem).toHaveBeenCalledExactlyOnceWith(newPiItem("/mnt/notes", null))
    expect(screen.queryByText(/takes images only/)).toBeNull()
  })

  it("with a PDF goes to the chat's model without a folder", async () => {
    const onOpenItem = await renderEmptyChat()
    await sendWith([{ ...PDF, noExtract: true }])

    await waitFor(() => expect(chatRequests).not.toEqual([]))
    expect(onOpenItem).not.toHaveBeenCalled()
  })
})

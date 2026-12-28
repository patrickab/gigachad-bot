// The files of an empty chat's draft: picking a folder takes them into the new-session launcher, which takes images only.
// - The real `TabContent`, composer and folder picker; the tab's surface is stubbed to its chat and the images it hands the launcher
// - Attachments go in through the composer handle of `useTabChat`, as the mounted-file and document pickers add them
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode, RefObject } from "react"
import { composerEditor, draftText, pressKey, sendText } from "@/components/ui/__tests__/composerDriver"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { newPiItem, TabContext, type TabContextValue } from "@/contexts/TabContext"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { appendComposerDraft, forgetComposerDraft, newChatDraftKey } from "@/features/conversation/composer/useComposerDraft"
import type { CarriedDraft } from "@/features/pi/PiTab"
import { resetResources } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"

const { composer, chatRequests, carried } = vi.hoisted(() => ({
  carried: { draft: null as CarriedDraft | null },
  composer: { ref: null as RefObject<ChatInputHandle | null> | null },
  chatRequests: [] as unknown[],
}))

vi.mock("../useTabChat", async (importOriginal) => {
  const { useTabChat } = await importOriginal<typeof import("../useTabChat")>()
  return {
    useTabChat: (options: Parameters<typeof useTabChat>[0]) => {
      const tabChat = useTabChat(options)
      composer.ref = tabChat.chatProps.chatInputRef
      return tabChat
    },
  }
})
vi.mock("../WorkspaceSurface", () => ({
  WorkspaceSurface: ({ chatBody, launcher }: { chatBody: ReactNode; launcher: { carried: CarriedDraft | null } }) => {
    carried.draft = launcher.carried
    return chatBody
  },
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fileRootPaths: async () => ["/mnt/notes"],
  fetchPiRepositories: async () => [],
  fetchThreads: async () => [],
  fetchHarnesses: async () => [],
  fetchSkills: async () => [],
  saveChat: async () => {},
  // Never ends: the tests of attached files add them through the composer handle
  uploadFile: () => new Promise(() => {}),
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
  useQuietResource: () => undefined,
  useQuietResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => ({ refreshAll: async () => {} }) }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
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
    config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false,
  },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

/** An empty chat; answers the spy asked to show the launcher. */
async function renderEmptyChat(selectedModel = "m") {
  const setWorkspaceItem = vi.fn()
  const tab = { ...emptyTab.tab, config: { ...emptyTab.tab.config, selectedModel } }
  await act(async () => {
    render(<TabContext.Provider value={{ ...emptyTab, tab, setWorkspaceItem }}><TabContent onOpenChat={noop} onOpenItem={noop} reveal={{ historyFile: null, qaIndex: null, seq: 0 }} /></TabContext.Provider>)
  })
  return setWorkspaceItem
}

async function pickFolder() {
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Project: none" })))
  fireEvent.click(await screen.findByRole("option", { name: /Not yet used/ }))
  await act(async () => fireEvent.click(await screen.findByRole("option", { name: "notes" })))
}

const attach = (attachments: Attachment[]) => act(() => attachments.forEach((attachment) => composer.ref!.current!.addAttachment(attachment)))

afterEach(() => {
  cleanup()
  resetResources()
  chatRequests.length = 0
  carried.draft = null
  forgetComposerDraft(newChatDraftKey("t1"))
})

describe("the files of an empty chat", () => {
  it.each([
    { file: "a PDF", attachments: [PDF], refused: ["report.pdf"] },
    { file: "a video", attachments: [VIDEO], refused: ["demo.mp4"] },
    { file: "an image beside a PDF", attachments: [IMAGE, PDF], refused: ["report.pdf"] },
  ])("with $file no launcher opens in a picked folder, the notice names the file and the draft stays", async ({ attachments, refused }) => {
    appendComposerDraft(newChatDraftKey("t1"), "summarise this")
    const setWorkspaceItem = await renderEmptyChat()
    attach(attachments)
    await pickFolder()

    expect(setWorkspaceItem).not.toHaveBeenCalled()
    const notice = screen.getByText(/takes images only/)
    for (const name of refused) expect(notice.textContent).toContain(name)
    expect(notice.textContent).not.toContain(IMAGE.name)
    expect(draftText(composerEditor())).toBe("summarise this")
    for (const { name } of attachments) expect(screen.getByText(name)).toBeInTheDocument()
  })

  it("an image goes with the picked folder into the launcher", async () => {
    const setWorkspaceItem = await renderEmptyChat()
    attach([IMAGE])
    await pickFolder()

    expect(setWorkspaceItem).toHaveBeenCalledExactlyOnceWith(newPiItem("/mnt/notes", null))
    expect(carried.draft?.attachments.map(({ name }) => name)).toEqual([IMAGE.name])
    expect(screen.queryByText(/takes images only/)).toBeNull()
  })

  it("no launcher opens while a file uploads, the notice says why", async () => {
    const setWorkspaceItem = await renderEmptyChat()
    act(() => composer.ref!.current!.addFiles([new File(["frog"], IMAGE.name, { type: IMAGE.mime })]))
    await pickFolder()

    expect(setWorkspaceItem).not.toHaveBeenCalled()
    expect(screen.getByText(/still uploading/)).toBeInTheDocument()
  })

  it("a PDF goes to the chat's model without a folder", async () => {
    const setWorkspaceItem = await renderEmptyChat()
    attach([{ ...PDF, noExtract: true }])
    await act(async () => sendText(composerEditor(), "summarise this"))

    await waitFor(() => expect(chatRequests).not.toEqual([]))
    expect(chatRequests[0]).toMatchObject({ draws_diagrams: true })
    expect(setWorkspaceItem).not.toHaveBeenCalled()
  })
})

it("a chat without a model sends nothing, says why and keeps the draft", async () => {
  appendComposerDraft(newChatDraftKey("t1"), "summarise this")
  await renderEmptyChat("")
  await act(async () => pressKey(composerEditor(), "Enter"))

  expect(screen.getByText("Pick a model first.")).toBeInTheDocument()
  expect(draftText(composerEditor())).toBe("summarise this")
  expect(chatRequests).toEqual([])
})

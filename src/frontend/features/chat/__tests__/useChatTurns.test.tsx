// A question whose attachments cannot be read: it goes back into the composer, and the chat keeps no trace of it.
import { afterEach, beforeAll, expect, it, vi } from "vitest"
import { act, cleanup, render, screen, waitFor } from "@testing-library/react"
import { createRef } from "react"
import { composerEditor, draftText, pressKey, sendText } from "@/components/ui/__tests__/composerDriver"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { ChatContainer } from "@/features/chat/ChatContainer"
import { createChatStore } from "@/features/chat/chatStore"
import { useChatTurns } from "@/features/chat/useChatTurns"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { useStore } from "@/hooks/useStore"
import type { Attachment } from "@/lib/domain/types"

const { parseFiles, requests } = vi.hoisted(() => ({ parseFiles: vi.fn(), requests: [] as { user_msg: string }[] }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchSkills: async () => [],
  parseFiles,
  createChatStream: (request: { user_msg: string }) => {
    requests.push(request)
    return { abort: () => {}, async *[Symbol.asyncIterator]() { yield { event: "token", data: "Frogs" }; yield { event: "done", data: "" } } }
  },
}))
vi.mock("@/features/chat/useEnabledTools", () => ({ useEnabledTools: () => ({ enabledTools: [] }) }))
vi.mock("@/features/chat/ToolsMenu", () => ({ ToolsMenu: () => null }))
vi.mock("@/features/conversation/composer/DrawingAttach", () => ({ DrawingAttach: () => null }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
// jsdom has no layout or scrolling
beforeAll(() => { Element.prototype.scrollIntoView = () => {} })
afterEach(cleanup)

const PAPER: Attachment = { name: "paper.pdf", mime: "application/pdf", url: "/paper.pdf", active: true }
const config = { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }
const prompts = {}
const track = <T,>(work: () => Promise<T>) => work()

it("tells the cause, adds and saves no answer, and leaves text and attachment ready to send again", async () => {
  parseFiles.mockRejectedValueOnce(new Error("parser down"))
  const chat = createChatStore()
  const save = vi.fn(async () => {})
  const composer = createRef<ChatInputHandle>()
  function Chat() {
    const turns = useChatTurns({ chat, chatId: "c1", projectSlug: null, config, reasoningEffort: "none", prompts, historyLoading: false, track, save })
    const { messages, isStreaming } = useStore(chat, (state) => state)
    return (
      <ChatContainer
        chatId="c1" messages={messages} isStreaming={isStreaming} chatInputRef={composer} onCancel={() => {}}
        onSend={(text, attachments) => turns.handleSend(text, attachments).then(() => {})}
        composerNotice={turns.turnError ?? undefined}
      />
    )
  }
  render(<Chat />)
  act(() => composer.current!.addAttachment(PAPER))

  sendText(composerEditor(), "Summarise it")

  expect(await screen.findByText(/parser down/)).toBeInTheDocument()
  expect(chat.get().messages).toEqual([])
  expect(save).not.toHaveBeenCalled()
  expect(requests).toEqual([])
  expect(draftText(composerEditor())).toBe("Summarise it")
  expect(composer.current!.attachments()).toEqual([PAPER])

  parseFiles.mockResolvedValueOnce([{ name: PAPER.name, parsedMd: "About frogs", extractionFailed: false }])
  pressKey(composerEditor(), "Enter")

  await waitFor(() => expect(save).toHaveBeenCalledOnce())
  expect(requests.map(({ user_msg }) => user_msg)).toEqual([expect.stringMatching(/About frogs[^]*Summarise it/)])
  expect(screen.queryByText(/parser down/)).toBeNull()
  expect(draftText(composerEditor())).toBe("")
})

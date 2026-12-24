import type { OpenedWorkbenchChat, WorkbenchChatKind, WorkbenchPdfText } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { DocumentChat } from "@/hooks/useDocumentChat"

/** Thread `id` in `cwd`, on Pi's Haiku at thinking `low`. */
export function threadSummary({ id, cwd, title = null, updatedAt = "2026-01-01T00:00:00Z" }: {
  id: string
  cwd: string
  title?: string | null
  updatedAt?: string
}): ThreadSummary {
  return {
    threadId: id,
    title,
    cwd,
    harness: "pi",
    model: { harness: "pi", model: "anthropic/claude-haiku-4-5", thinking: "low" },
    role: "workbench-markdown",
    createdAt: "2026-01-01T00:00:00Z",
    updatedAt,
    status: "idle",
    archived: false,
    pinned: false,
    isReadOnly: false,
    parentThreadId: null,
    imported: null,
  }
}

/** An opened workbench chat of thread `id` in `cwd`: new (no user message) unless `hasUserMessage` says otherwise. */
export function openedChat({ id, cwd, kind = "markdown", hasUserMessage = false, moved = [], pdfText = null, templates = null }: {
  id: string
  cwd: string
  kind?: WorkbenchChatKind
  hasUserMessage?: boolean
  moved?: string[]
  pdfText?: WorkbenchPdfText | null
  templates?: string | null
}): OpenedWorkbenchChat {
  return { thread: threadSummary({ id, cwd }), hasUserMessage, link: { active: id, sessionIds: [id], moved }, kind, cwd, pdfText, templates }
}

/** Stand-in for `DocumentChat`: the chat's key, shown thread and lead, and the draft insertion. */
export function FakeDocumentChat({ chat, insertion }: { chat: DocumentChat; insertion?: PiInsertion | null }) {
  return <>
    <p>chat {chat.path} {chat.opened?.thread.threadId ?? "none"} {chat.lead ?? "no lead"}</p>
    {insertion && <pre data-testid="draft">{insertion.text}</pre>}
  </>
}

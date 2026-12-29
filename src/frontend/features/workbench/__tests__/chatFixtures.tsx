// Threads and opened workbench chats for the workbench chat tests.
import { threadSummary } from "@/__tests__/threadFixtures"
import type { OpenedWorkbenchChat, WorkbenchChatKind, WorkbenchPdfText } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"

/** A workbench's thread, on Pi's Haiku at thinking `low`. */
export function workbenchThread(id: string, overrides: Partial<ThreadSummary>): ThreadSummary {
  return threadSummary(id, {
    harness: "pi",
    model: { harness: "pi", model: "anthropic/claude-haiku-4-5", thinking: "low" },
    role: "workbench-markdown",
    ...overrides,
  })
}

/** An opened workbench chat of thread `id` in `cwd`. */
export function openedChat({ id, cwd, kind = "markdown", moved = [], pdfText = null, templates = null }: {
  id: string
  cwd: string
  kind?: WorkbenchChatKind
  moved?: string[]
  pdfText?: WorkbenchPdfText | null
  templates?: string | null
}): OpenedWorkbenchChat {
  return { thread: workbenchThread(id, { cwd }), link: { active: id, sessionIds: [id], moved }, kind, cwd, pdfText, templates }
}

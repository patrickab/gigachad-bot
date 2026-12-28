// The lead of a document chat: the lines that tell its agent which file it is about, and when a message still owes them.
import type { OpenedWorkbenchChat, ThreadItem } from "@/lib/client"
import { SKILL_CALL, type SendMode } from "@/lib/domain/threads"
import { baseName, relativeIn } from "@/lib/paths"
import { createStore } from "@/lib/store"

/** A lead an open document's chat still owes its thread, for the thread's other views to send. */
export interface OwedLead {
  threadId: string
  lead: string
  onSent: () => void
}

export const owedLeads = createStore<readonly OwedLead[]>([])

export function fileLead(path: string, cwd: string): string {
  return `File: ${relativeIn(cwd, path)}`
}

export function projectLead(folder: string, root: string | null, cwd: string): string {
  const lead = `Project: ${relativeIn(cwd, folder)}`
  return root === null ? lead : `${lead}, root: ${relativeIn(folder, root)}`
}

export function canvasLead(key: string): string {
  return `Canvas: ${baseName(key)}`
}

/** A naming line, the lines `workbenchLead` adds, then the blank line of `withLead` or the end of a title. */
const FILE_LEAD = /^(?:File|Project|Canvas): [^\n]*(?:\nText: [^\n]*)?(?:\nTemplates: [^\n]*)?(?:\n\n|\n?$)/

/** `text`, a first message or a title cut from one, without its lead. */
export function withoutFileLead(text: string): string {
  return text.replace(FILE_LEAD, "")
}

export function workbenchLead(named: string, chat: OpenedWorkbenchChat): string {
  const lines = [named]
  if (chat.pdfText?.state === "ready") lines.push(`Text: ${relativeIn(chat.thread.cwd, chat.pdfText.path)}`)
  if (chat.templates) lines.push(`Templates: ${chat.templates}`)
  return lines.join("\n")
}

/** Whether the file moved away from the shown thread since it was last told the file's path. */
export function hasFileMoved(chat: OpenedWorkbenchChat): boolean {
  return chat.link.moved.includes(chat.thread.threadId)
}

export function holdsUserMessage(items: ThreadItem[]): boolean {
  return items.some((item) => item.kind === "user")
}

/** Whether the shown thread still has to be told its file: it holds no user message, or the file moved away from it. */
export function isLeadOwed(chat: OpenedWorkbenchChat, hasUserMessage: boolean): boolean {
  return !hasUserMessage || hasFileMoved(chat)
}

/** `text` led by `lead`; a command (`/name`) or skill call (`$name`) goes without, as it must stay first. */
export function withLead(text: string, lead: string | undefined): string {
  if (!lead || text.trimStart().startsWith("/") || SKILL_CALL.test(text)) return text
  return `${lead}\n\n${text}`
}

export function sendModeOf(queueMode: "steer" | "followUp", isRunning: boolean): SendMode {
  if (!isRunning) return "prompt"
  return queueMode === "followUp" ? "followUp" : "steer"
}

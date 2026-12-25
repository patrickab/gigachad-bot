// The file lead of a workbench chat (contract workbench-chat): the lines that name a chat's file to its thread, when a
// prompt owes them, and how they lead it. UI-free; the desktop workbench chat (`features/workbench`, `features/pi/ThreadView`)
// and the phone's document chat (`features/mobile/workbench`) both build their first prompt from here.
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
// - A lead is owed while the thread's transcript (an imported history included) holds no user message, or the file moved
//   away from the thread (the opened chat's link), never by a message count; a moved thread is marked informed (`markWorkbenchChatInformed`) once the lead went out
=======
// - Whether a lead is owed comes from the thread's transcript (no user message yet) and the opened chat (the file moved
//   away from the thread), never from a message count; a moved thread is marked informed (`markWorkbenchChatInformed`) once the lead went out
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
// - A Pi command (`/name`) never carries the lead: the command must stay first
import type { OpenedWorkbenchChat, ThreadItem } from "@/lib/client"
import type { SendMode } from "@/lib/domain/threads"
import { baseName, relativeIn } from "@/lib/paths"

/** The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute. */
export function fileLead(path: string, cwd: string): string {
  return `File: ${relativeIn(cwd, path)}`
}

/** The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else absolute) and its root file relative to the folder. */
export function projectLead(folder: string, root: string | null, cwd: string): string {
  const lead = `Project: ${relativeIn(cwd, folder)}`
  return root === null ? lead : `${lead}, root: ${relativeIn(folder, root)}`
}

/** The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. */
export function canvasLead(key: string): string {
  return `Canvas: ${baseName(key)}`
}

/** `text` without the `File:`, `Project:`, `Canvas:`, `Text:` or `Templates:` lines a lead put in front of a first message, so chat titles show the request. */
export function withoutFileLead(text: string): string {
  return text.replace(/^(?:(?:File|Project|Canvas|Text|Templates): [^\n]*\n)*(?:(?:File|Project|Canvas|Text|Templates): [^\n]*)?\n*/, "")
}

/** The lead of `chat`: the `named` lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template sets' `Templates:` line. */
export function workbenchLead(named: string, chat: OpenedWorkbenchChat): string {
  const lines = [named]
  if (chat.pdfText?.state === "ready") lines.push(`Text: ${relativeIn(chat.cwd, chat.pdfText.path)}`)
  if (chat.templates) lines.push(`Templates: ${chat.templates}`)
  return lines.join("\n")
}

/** Whether the file moved away from the shown thread since it was last told the file's path. */
export function hasFileMoved(chat: OpenedWorkbenchChat): boolean {
  return chat.link.moved.includes(chat.thread.threadId)
}

/** Whether the transcript `items` hold a user message, so their thread already got the lead naming the file. */
export function holdsUserMessage(items: ThreadItem[]): boolean {
  return items.some((item) => item.kind === "user")
}

/** Whether the shown thread still has to be told its file: it holds no user message, or the file moved. */
export function isLeadOwed(chat: OpenedWorkbenchChat, hasUserMessage: boolean): boolean {
  return !hasUserMessage || hasFileMoved(chat)
}

/** `text` led by `lead` and a blank line, unless there is no lead or `text` is a Pi command (`/name`), which must stay first. */
export function withLead(text: string, lead: string | undefined): string {
  if (!lead || text.trimStart().startsWith("/")) return text
  return `${lead}\n\n${text}`
}

/** How a send is delivered: a new turn while idle, else steered into the running one or queued after it. */
export function sendModeOf(queueMode: "steer" | "followUp", isRunning: boolean): SendMode {
  if (!isRunning) return "prompt"
  return queueMode === "followUp" ? "followUp" : "steer"
}

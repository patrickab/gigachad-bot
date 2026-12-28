// Begins a chat on the phone: saves it empty, so it is listed and reopens whatever happens to the reply, and leaves the first
// message as its draft, sent once the chat is opened.
import { saveChat } from "@/lib/client"
import { buildHistoryFile } from "@/lib/domain/historyFile"
import { addToDraft, updateDraft, type DraftMessage } from "../drafts"

const MAX_TITLE_CHARS = 60

export const chatDraftKey = (historyFile: string): string => `chat:${historyFile}`

/** The first line of the chat's first message, cut at a word. */
export function chatTitleOf(text: string): string {
  const line = text.trim().split("\n", 1)[0].trim()
  if (line.length <= MAX_TITLE_CHARS) return line || "New chat"
  const cut = line.slice(0, MAX_TITLE_CHARS)
  return cut.slice(0, cut.lastIndexOf(" ") > 0 ? cut.lastIndexOf(" ") : MAX_TITLE_CHARS)
}

/** Resolves the history file of the new chat. */
export async function beginChat(first: DraftMessage, model: string, projectSlug: string | null): Promise<string> {
  const title = chatTitleOf(first.text)
  // The id's start keeps two chats of the same title apart: a history file is addressed by its name
  const chatId = crypto.randomUUID()
  const fileTitle = title.replace(/[^\p{L}\p{N} _-]+/gu, " ").trim() || "New chat"
  const historyFile = buildHistoryFile(`${fileTitle} ${chatId.slice(0, 6)}.json`, projectSlug)
  await saveChat(historyFile, projectSlug, [], { chatId, title })
  addToDraft(chatDraftKey(historyFile), first, "front")
  updateDraft(chatDraftKey(historyFile), { model, isSentOnOpen: true })
  return historyFile
}

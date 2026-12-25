// Beginning a chat on the phone: its history file is saved empty first, so it is listed and reopens whatever happens to the
// reply. Its first message waits as the chat's draft, which the chat screen sends on the model held here.
import { saveChat } from "@/lib/client"
import { buildHistoryFile } from "@/lib/domain/historyFile"
import { addToDraft, type DraftMessage } from "../drafts"

const MAX_TITLE_CHARS = 60

const firstModels = new Map<string, string>()

export const chatDraftKey = (historyFile: string): string => `chat:${historyFile}`

/** The chat's title from its first message: the first line, cut at a word. */
export function chatTitleOf(text: string): string {
  const line = text.trim().split("\n", 1)[0].trim()
  if (line.length <= MAX_TITLE_CHARS) return line || "New chat"
  const cut = line.slice(0, MAX_TITLE_CHARS)
  return cut.slice(0, cut.lastIndexOf(" ") > 0 ? cut.lastIndexOf(" ") : MAX_TITLE_CHARS)
}

/** Save an empty chat titled after `first` and leave `first` to its screen; resolves its history file. */
export async function beginChat(first: DraftMessage, model: string, projectSlug: string | null): Promise<string> {
  const title = chatTitleOf(first.text)
  // The id's start keeps two chats of the same title apart: a history file is addressed by its name
  const chatId = crypto.randomUUID()
  const fileTitle = title.replace(/[^\p{L}\p{N} _-]+/gu, " ").trim() || "New chat"
  const historyFile = buildHistoryFile(`${fileTitle} ${chatId.slice(0, 6)}.json`, projectSlug)
  await saveChat(historyFile, projectSlug, [], { chatId, title })
  addToDraft(chatDraftKey(historyFile), first, "front")
  firstModels.set(historyFile, model)
  return historyFile
}

/** The model to send the chat's draft on by itself, once: only a chat just begun has one. */
export function takeFirstModel(historyFile: string): string | undefined {
  const model = firstModels.get(historyFile)
  firstModels.delete(historyFile)
  return model
}

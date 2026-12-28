// A chat message's attachments: their URLs, the text the model reads of them, the send request and deleting uploads.
import type { Attachment, ChatRequest, Message } from "@/lib/domain/types"
import { apiRoot, chatFileUrl, deleteAttachment, fileViewerRawUrl, ApiError } from "@/lib/client"
import { isImageAttachment, withReferenceRead, type ReferenceReads } from "@/features/conversation/attachments"

const isActiveImage = (a: Attachment) => a.active && isImageAttachment(a)

// Stored URLs name the API origin of upload time, and only their path still finds the upload:
// a moved or branched chat's uploads stay under their first chat and project
function rebaseOnApiOrigin(url: string): string | null {
  try {
    const u = new URL(url)
    return `${apiRoot()}${u.pathname.slice(Math.max(0, u.pathname.indexOf("/api/")))}${u.search}`
  } catch {
    return null
  }
}

/** A key like `project/<slug>/document/...`, not a file on disk or a library PDF. */
function isAppDocumentKey(vaultPath: string): boolean {
  return !vaultPath.startsWith("/") && !vaultPath.startsWith("PDFs/")
}

export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment {
  const active = a.active !== undefined ? a.active : !isImageAttachment(a)
  // A rename rewrites an app document's key, not its stored URL
  if (a.vaultPath && isAppDocumentKey(a.vaultPath)) return { ...a, active, url: fileViewerRawUrl(a.vaultPath) }
  const rebased = a.url ? rebaseOnApiOrigin(a.url) : null
  const url = rebased ?? (a.vaultPath ? fileViewerRawUrl(a.vaultPath) : chatId ? chatFileUrl(chatId, a.name, slug) : a.url)
  return { ...a, active, url }
}

export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message {
  if (!msg.attachments?.length) return msg
  return withAttachments(msg, msg.attachments.map((a) => normalizeAttachment(a, chatId, slug)))
}

export function buildHiddenContent(attachments: Attachment[]): string {
  const textParts: string[] = []
  for (const a of attachments) {
    if (!a.active) continue
    if (isImageAttachment(a)) continue
    const content = a.parsedMd ?? a.content
    if (content) textParts.push(`### ${a.name}\n\n${content}`)
  }
  return textParts.length > 0
    ? "**Attached files:**\n\n" + textParts.join("\n\n") + "\n\n## END"
    : ""
}

/** Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. */
export function withAttachments(msg: Message, attachments: Attachment[]): Message {
  return { ...msg, attachments, hiddenContent: buildHiddenContent(attachments) || undefined }
}

export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined {
  return msg?.attachments?.find((a) => a.name === name)
}

/** `update` answering null drops the attachment; returns null when `msg` has no attachments. */
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null {
  if (!msg.attachments) return null
  return withAttachments(msg, msg.attachments.flatMap((a) => a.name === name ? (update(a) ?? []) : [a]))
}

const ATTACHMENT_ONLY_PROMPT = "Please review the attached document and provide a summary."

export function composeUserMessage(text: string, hiddenContent = ""): string {
  const prompt = text.trim() ? text : ATTACHMENT_ONLY_PROMPT
  return hiddenContent ? `${hiddenContent}\n\n${prompt}` : prompt
}

const UPLOAD_KEY_IN_URL = /\/api\/assets\/(attachment\/[^?#]+)/

function uploadKey(attachment: Attachment): string | null {
  const encodedKey = UPLOAD_KEY_IN_URL.exec(attachment.url)?.[1]
  return encodedKey ? decodeURIComponent(encodedKey) : null
}

// `img_paths` names an upload by its storage key, as names like `img-01.png` repeat in every chat. Without an upload URL the
// backend looks the name up in the open chat; a live reference has none, its name could be another image there
function imagePath(image: Attachment): string | null {
  return uploadKey(image) ?? (image.vaultPath ? null : image.name)
}

const activeImagePaths = (attachments: Attachment[]) => attachments.filter(isActiveImage).flatMap((a) => imagePath(a) ?? [])

/** The `img_paths` of every image switched on in the user's messages. */
export function collectActiveImagePaths(messages: Message[]): string[] {
  return messages.filter((m) => m.role === "user").flatMap((m) => activeImagePaths(m.attachments ?? []))
}

type ParseAttachments = (chatId: string, names: string[], slug: string | null) => Promise<{ name: string; parsedMd: string | null; extractionFailed: boolean; extractionAdvice?: string | null }[]>

/** Add the text of uploads that carry none yet; rejects when the extraction of an upload or an active reference failed. */
export async function withParsedAttachments(attachments: Attachment[], chatId: string, slug: string | null, parse: ParseAttachments): Promise<Attachment[]> {
  const lackingText = attachments.filter((a) => !isImageAttachment(a) && !a.content && !a.parsedMd && !a.noExtract)
  const needsParsing = lackingText.filter((a) => !a.vaultPath)
  const failedReferences = lackingText.filter((a) => a.vaultPath && a.active && a.extractionFailed)
  const parsed = needsParsing.length > 0 ? await parse(chatId, needsParsing.map((a) => a.name), slug) : []
  const failed = [...failedReferences, ...parsed.filter((result) => result.extractionFailed)]
  if (failed.length > 0) {
    const names = failed.map((result) => result.name).join(", ")
    const advice = failed.find((result) => result.extractionAdvice)?.extractionAdvice
    throw new Error(`Text extraction failed: ${names}${advice ? `. ${advice}` : ""}`)
  }
  return attachments.map((a) => {
    if (!needsParsing.includes(a)) return a
    const p = parsed.find((r) => r.name === a.name)
    return { ...a, parsedMd: p?.parsedMd ?? undefined }
  })
}

/** Untouched messages keep their identity. */
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[] {
  if (reads.size === 0) return messages
  return messages.map((m) => m.attachments?.some((a) => a.vaultPath && reads.has(a.vaultPath))
    ? withAttachments(m, m.attachments.map((a) => withReferenceRead(a, reads)))
    : m)
}

const CHAT_UPLOAD_KEY = /^attachment\/(?:project\/([^/]+)\/)?chat\/([^/]+)\/(.+)$/

/**
 * Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.
 * The source of a live reference stays, as does another chat's upload, which a branch shows.
 */
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void> {
  if (attachment.vaultPath) return
  const key = uploadKey(attachment)
  // Then it is the chat's own upload of that name
  if (key === null) return deleteAttachment(chatId, attachment.name, projectSlug)

  const upload = CHAT_UPLOAD_KEY.exec(key)
  if (!upload) return
  const [, uploadSlug = null, uploadChatId, uploadName] = upload
  if (uploadChatId !== chatId) return
  try {
    await deleteAttachment(chatId, uploadName, uploadSlug)
  } catch (error) {
    const isMissing = error instanceof ApiError && error.status === 404
    // A moved chat's uploads stay under the URL's project, but a renamed project takes them along
    const mayBeRenamed = uploadSlug !== null && projectSlug !== null && uploadSlug !== projectSlug
    if (!isMissing || !mayBeRenamed) throw error
    await deleteAttachment(chatId, uploadName, projectSlug)
  }
}

/** Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails. */
export async function buildAttachedSend(
  opts: {
    text: string
    /** Already marked active. */
    attachments: Attachment[]
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }> {
  const { text, attachments, priorMessages, chatId, slug, baseParams } = opts

  const enriched = await withParsedAttachments(attachments, chatId, slug, parse)

  const priorImgPaths = collectActiveImagePaths(priorMessages)
  const newImgPaths = activeImagePaths(enriched)

  const request: ChatRequest = {
    ...baseParams,
    chat_id: chatId,
    user_msg: composeUserMessage(text, buildHiddenContent(enriched)),
    img_paths: [...priorImgPaths, ...newImgPaths],
    project_slug: slug,
  }

  return { enriched, request }
}

/** Switch off the images named in `sentPaths`. */
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[] {
  if (sentPaths.length === 0) return messages
  const sent = new Set(sentPaths)
  return messages.map((m) => {
    if (m.role !== "user" || !m.attachments) return m
    let changed = false
    const attachments = m.attachments.map((a) => {
      const path = isActiveImage(a) ? imagePath(a) : null
      if (path !== null && sent.has(path)) {
        changed = true
        return { ...a, active: false }
      }
      return a
    })
    return changed ? { ...m, attachments } : m
  })
}

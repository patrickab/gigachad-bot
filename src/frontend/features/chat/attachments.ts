// The chat's side of attachments: normalizing stored URLs, the model-facing hidden content and request, and deleting uploads.
// - A persisted attachment URL is rebased onto the current API origin, keeping its path
// - An app document loads from its `vaultPath` instead: a rename rewrites that key, not the stored URL
// - A request and a removal name an upload by the storage key in its URL: names like `img-01.png` repeat in every chat
// - A branch shows uploads of its parent: only the chat an upload was made in deletes it
import type { Attachment, ChatRequest, Message, ToolCallRecord } from "@/lib/domain/types"
import { apiRoot, chatFileUrl, deleteAttachment, fetchPlotFigure, fileViewerRawUrl, ApiError } from "@/lib/client"
import { isImageAttachment, withReferenceRead, type ReferenceReads } from "@/features/conversation/attachments"
import { toolPayload } from "@/lib/toolCalls"

interface ToolArtifactDocument {
  name: string
  content: string
}

function artifactName(call: ToolCallRecord, extension: string): string {
  const id = call.id.replace(/[^a-zA-Z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "generated"
  return `${call.name}-${id}${extension}`
}

/** Turn a renderable chat-tool result into a normal document for later reuse. */
export async function toolArtifactDocument(call: ToolCallRecord): Promise<ToolArtifactDocument | null> {
  const payload = toolPayload(call)
  if (payload.family === "diagram" && payload.mermaid !== null) {
    return {
      name: artifactName(call, ".md"),
      content: `# Mermaid diagram\n\n\`\`\`mermaid\n${payload.mermaid}\n\`\`\`\n`,
    }
  }
  if (payload.family === "mindmap" && payload.content !== null) {
    return { name: artifactName(call, ".md"), content: payload.content }
  }
  if (payload.family === "plot") {
    const figure = payload.figureAsset ? await fetchPlotFigure(payload.figureAsset) : payload.figure
    return figure && { name: artifactName(call, ".plot.json"), content: JSON.stringify(figure, null, 2) }
  }
  return null
}

const isActiveImage = (a: Attachment) => a.active && isImageAttachment(a)

// Stored `url`s are absolute against whatever API origin was active at upload time
// (e.g. an old localhost dev backend), so trusting them breaks loads on other origins.
// Path+query is the only reliable locator: chat_id/slug are NOT stable, since uploads
// stay under the project active at send time even when a chat is moved or branched.
// Rebase its `/api/...` path onto the current backend, and rebuild from (chatId, slug) only without a stored URL.
function rebaseOnApiOrigin(url: string): string | null {
  try {
    const u = new URL(url)
    return `${apiRoot()}${u.pathname.slice(Math.max(0, u.pathname.indexOf("/api/")))}${u.search}`
  } catch {
    return null
  }
}

/** Whether `vaultPath` is the key of an app document (e.g. `project/<slug>/document/...`), not a file on disk or a library PDF. */
function isAppDocumentKey(vaultPath: string): boolean {
  return !vaultPath.startsWith("/") && !vaultPath.startsWith("PDFs/")
}

export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment {
  const active = a.active !== undefined ? a.active : !isImageAttachment(a)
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

/** The attachment of `msg` named `name`, if any. */
export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined {
  return msg?.attachments?.find((a) => a.name === name)
}

/** `msg` with its attachment `name` replaced by `update(attachment)` (null drops it) and `hiddenContent` rebuilt; null when `msg` has no attachments. */
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null {
  if (!msg.attachments) return null
  return withAttachments(msg, msg.attachments.flatMap((a) => a.name === name ? (update(a) ?? []) : [a]))
}

const ATTACHMENT_ONLY_PROMPT = "Please review the attached document and provide a summary."

/** The text the model receives for a user turn: attached-file content ahead of the prompt, with a default prompt for attachment-only turns. */
export function composeUserMessage(text: string, hiddenContent = ""): string {
  const prompt = text.trim() ? text : ATTACHMENT_ONLY_PROMPT
  return hiddenContent ? `${hiddenContent}\n\n${prompt}` : prompt
}

const UPLOAD_KEY_IN_URL = /\/api\/assets\/(attachment\/[^?#]+)/

/** The storage key of the upload the attachment's URL shows, null when it shows none. */
function uploadKey(attachment: Attachment): string | null {
  const encodedKey = UPLOAD_KEY_IN_URL.exec(attachment.url)?.[1]
  return encodedKey ? decodeURIComponent(encodedKey) : null
}

/**
 * What `img_paths` calls an image: the storage key its URL shows it from.
 *
 * - An image without an upload URL goes by its name, which the backend looks up in the open chat
 * - A live reference is no upload and has none: its name could be another image of the chat
 */
function imagePath(image: Attachment): string | null {
  return uploadKey(image) ?? (image.vaultPath ? null : image.name)
}

const activeImagePaths = (attachments: Attachment[]) => attachments.filter(isActiveImage).flatMap((a) => imagePath(a) ?? [])

/** The `img_paths` of every image switched on in `messages`. */
export function collectActiveImagePaths(messages: Message[]): string[] {
  return messages.filter((m) => m.role === "user").flatMap((m) => activeImagePaths(m.attachments ?? []))
}

type ParseAttachments = (chatId: string, names: string[], slug: string | null) => Promise<{ name: string; parsedMd: string | null; extractionFailed: boolean; extractionAdvice?: string | null }[]>

/**
 * Parse the uploaded non-image attachments that carry no text yet (PDFs, unless declined) and merge the markdown in.
 *
 * - Rejects when an extraction failed, of an upload or of an active reference, which its read reports and is never parsed here
 */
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

/** `messages` with every reference in `reads` updated and the text the model reads rebuilt. Untouched messages keep their identity. */
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[] {
  if (reads.size === 0) return messages
  return messages.map((m) => m.attachments?.some((a) => a.vaultPath && reads.has(a.vaultPath))
    ? withAttachments(m, m.attachments.map((a) => withReferenceRead(a, reads)))
    : m)
}

const CHAT_UPLOAD_KEY = /^attachment\/(?:project\/([^/]+)\/)?chat\/([^/]+)\/(.+)$/

/**
 * Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.
 *
 * - An upload of another chat (a branch shows its parent's) and the source of a live reference stay
 * - Without an upload URL the attachment is the chat's own upload of that name
 * - The URL's project comes first: a moved chat's uploads stay there, and the open project can hold another file of that name
 * - A renamed project took its uploads along, so one missing under the URL's project is deleted under `projectSlug`
 */
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void> {
  if (attachment.vaultPath) return
  const key = uploadKey(attachment)
  if (key === null) return deleteAttachment(chatId, attachment.name, projectSlug)

  const upload = CHAT_UPLOAD_KEY.exec(key)
  if (!upload) return
  const [, uploadSlug = null, uploadChatId, uploadName] = upload
  if (uploadChatId !== chatId) return
  try {
    await deleteAttachment(chatId, uploadName, uploadSlug)
  } catch (error) {
    const isMissing = error instanceof ApiError && error.status === 404
    const mayBeRenamed = uploadSlug !== null && projectSlug !== null && uploadSlug !== projectSlug
    if (!isMissing || !mayBeRenamed) throw error
    await deleteAttachment(chatId, uploadName, projectSlug)
  }
}

// Pure attachment-intake transform: parses unparsed non-image attachments (via injected
// `parse`), merges results back, and assembles the ChatRequest with prior + new image
// paths. The optimistic placeholder and post-parse patch stay in the caller. Throws if
// `parse` throws or an extraction failed, and the caller renders the failure.
export async function buildAttachedSend(
  opts: {
    text: string
    attachments: Attachment[] // already marked active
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

/** Switch off the images a request named in its `img_paths`. */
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

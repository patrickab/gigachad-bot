// Chat upload routes under /files.
// - Typed by the backend's schema through `apiClient`; uploads send a FormData body, which openapi-fetch passes as is
import type { components } from "../generated/openapi"
import { chatFileUrl } from "../urls"
import { apiClient, dataOf, fileForm } from "../http/request"
import type { Attachment } from "@/lib/domain/types"

type Schemas = components["schemas"]
type AttachResult = Schemas["AttachResult"]
/** The schema types a multipart file part as a string. */
type UploadForm = Schemas["Body_upload_file_api_files_upload_post"]

function toChatAttachment(result: AttachResult, chatId: string, slug: string | null): Attachment {
  const { content, parsedMd, ...file } = result
  return { ...file, content: content ?? undefined, parsedMd: parsedMd ?? undefined, active: true, url: chatFileUrl(chatId, file.name, slug) }
}

export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment> {
  const query = { chat_id: chatId, slug, overwrite }
  const form = fileForm(file) as unknown as UploadForm
  return toChatAttachment(await dataOf(apiClient.POST("/api/files/upload", { params: { query }, body: form })), chatId, slug)
}

interface ParsedAttachment {
  name: string
  parsedMd: string | null
}

export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]> {
  const query = { chat_id: chatId, filenames, slug }
  const results = await dataOf(apiClient.POST("/api/files/parse", { params: { query } }))
  return results.map((result) => ({ ...result, parsedMd: result.parsedMd ?? null }))
}

export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void> {
  // keepalive: a deletion committed while the page unloads still reaches the backend
  const params = { path: { chat_id: chatId, filename }, query: { slug } }
  await dataOf(apiClient.DELETE("/api/files/chat/{chat_id}/att/{filename}", { params, keepalive: true }))
}
